// 按选择器取首个页面元素。
const $ = (selector) => document.querySelector(selector);
// 将匹配的页面元素转为数组，方便批量更新控件。
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const state = {
  config: null,
  material: "gravel",
  seed: 2026,
  mode: "circular",
  seamOpen: false,
  loading: false,
  result: null,
  view: 'tile',
  previewSize: 128,
  compare: false,
};

const els = {
  form: $("#controlForm"),
  material: $("#materialSelect"),
  materialNote: $("#materialNote"),
  seed: $("#seedInput"),
  randomSeed: $("#randomSeedButton"),
  modes: $$('input[name="mode"]'),
  sizes: $$("#quality button"),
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

// 短暂显示操作提示，并重置此前的隐藏计时器。
function showToast(message, duration = 4200) {
  els.toast.textContent = message;
  els.toast.classList.add("is-visible");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => els.toast.classList.remove("is-visible"), duration);
}

// 调用 JSON 接口，将请求失败统一转换为可显示的错误。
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

// 显示当前材质的模型状态及可用功能。
function setModelStatus(model) {
  const ready = Boolean(model.available);
  els.modelPill.classList.toggle("is-ready", ready);
  els.modelPill.classList.toggle("is-placeholder", !ready);
  const gpu = ready && model.device === "cuda";
  els.modelPillText.textContent = ready
    ? (gpu ? "GPU · CUDA" : model.device === "cpu" ? "CPU" : "模型已就绪")
    : "当前使用联调占位";
  els.backendBanner.classList.toggle("is-warning", !ready);
  els.backendBanner.classList.toggle("is-ready", ready);
  const device = gpu ? model.device_name + " · " : "";
  els.backendBanner.textContent = (ready ? device + model.label + "。" : "当前显示的不是 AI 生成结果。") + model.note;
  if (ready && model.hd_error) els.backendBanner.textContent += " " + model.hd_error + "，当前仅支持原版。";
}

// 根据配置填充材质选项并标记不可用项。
function renderMaterial(materials) {
  els.material.innerHTML = "";
  for (const material of materials) {
    const option = document.createElement("option");
    option.value = material.id;
    option.textContent = material.name + ({planned: "（规划中）", unavailable: "（缺少可用权重）"}[material.status] || "");
    option.disabled = material.status !== "ready";
    if (material.id === state.material) option.selected = true;
    els.material.append(option);
  }
  updateMaterialNote();
}

// 取得当前选中材质的配置记录。
function currentMaterial() {
  return state.config?.materials.find((item) => item.id === state.material);
}

// 读取当前材质的模型状态，缺省时使用全局状态。
function currentModel() {
  return currentMaterial()?.model ?? state.config.model;
}

// 显示选中材质的说明。
function updateMaterialNote() {
  const material = currentMaterial();
  if (!material) return;
  els.materialNote.textContent = material.description;
}

// 根据填充方式更新原理提示。
function updateModeNote() {
  const mode = state.config?.modes.find((item) => item.id === state.mode);
  if (mode) els.modeNote.textContent = `${mode.name}：${mode.description}`;
}

// 切换参考照片，同步显示材质名、图片来源与许可。
function renderReference() {
  const material = currentMaterial();
  if (!material) return;
  els.referenceImage.src = material.reference_url || "";
  els.referenceImage.alt = `${material.name}参考照片`;
  els.referenceCaption.textContent = `${material.name} · 512 × 512`;
  $("#materialName").textContent = `${material.name}（${material.english_name}）`;
  const credit = material.reference_credit ?? state.config.reference_credit;
  els.referenceCredit.textContent = `${credit.source}。${credit.license}。`;
  els.referenceCredit.title = credit.note;
  els.sourceText.textContent = `${credit.source}。${credit.license}。${credit.note}`;
}

// 生成期间锁定相关控件并更新加载提示。
function setLoading(isLoading) {
  state.loading = isLoading;
  const panels = $$(".panel");
  panels.forEach((panel) => panel.classList.toggle("is-loading", isLoading));
  els.generate.classList.toggle("is-busy", isLoading);
  for (const control of [els.generate, els.seed, els.randomSeed, els.material, ...els.modes,
                         ...els.sizes, $("#previewTab")]) {
    control.disabled = isLoading;
  }
  $("#compareTab").disabled = isLoading || !state.result?.is_model;
  els.exportLink.classList.toggle("is-disabled", isLoading || !state.result);
  els.generate.querySelector(".button-label").textContent = isLoading ? "生成中" : "生成贴图";
}

// 将生成结果同步到单图、平铺预览、对照和导出控件。
function applyResult(result, compare) {
  state.result = result;
  state.material = result.material;
  updateMaterialNote();
  renderReference();
  setModelStatus(currentModel());
  state.compare = compare && Boolean(result.comparison.length);
  if (!state.compare) state.previewSize = result.size[0];
  $("#preview").hidden = state.compare;
  $("#compare").hidden = !state.compare;
  $("#previewTab").setAttribute("aria-pressed", String(!state.compare));
  $("#compareTab").setAttribute("aria-pressed", String(state.compare));
  $("#quality").hidden = state.compare || !currentModel().hd_available;
  for (const button of els.sizes) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.size) === state.previewSize));
  }
  renderComparison();
  const imageVersion = result.single_url;
  els.singleImage.src = imageVersion;
  els.singleImage.alt = `种子 ${result.seed} 生成的${result.material_name}贴图`;
  els.tileImage.src = result.tile_url;
  els.tileImage.alt = `${result.material_name}贴图三乘三平铺预览`;
  els.shiftedImage.src = result.shifted_url;
  els.shiftedTileImage.src = result.shifted_tile_url;
  els.singleCaption.textContent = `种子 ${result.seed} · ${result.mode_name}`;
  const hd = result.size[0] === 512;
  const spec = `${result.size[0]} × ${result.size[1]} · RGB`;
  $("#outputSpec").textContent = spec + " · PNG";
  els.singleMeta.textContent = spec + " · " + (hd ? "128 × 128 生成后经 4 倍超分辨率增强" : result.is_model ? "AI 生成" : "联调占位");
  els.generatedBadge.textContent = hd ? "高清增强" : result.is_model ? "AI 生成" : "联调占位";
  els.generatedBadge.classList.toggle("is-warning", !result.is_model);
  els.generatedBadge.classList.toggle("is-ready", result.is_model);
  els.exportLink.href = result.export_url;
  els.exportLink.setAttribute("download", result.export_name);
  els.exportLink.classList.remove("is-disabled");
  updateModeNote();
}

// 校验随机种子并请求生成贴图，三组对照统一使用原生尺寸。
async function generate(compare = state.compare, size = state.previewSize, material = state.material) {
  if (state.loading) return;
  const seed = Number(els.seed.value);
  if (!els.seed.value.trim() || !Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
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
        material,
        seed: state.seed,
        mode: state.mode,
        size: compare ? 128 : size,
      }),
    });
    applyResult(result, compare);
  } catch (error) {
    showToast(error.message || "生成失败，请稍后再试。");
  } finally {
    setLoading(false);
  }
}

// 生成新的随机种子，优先使用浏览器提供的随机数。
function randomSeed() {
  const buffer = new Uint32Array(1);
  if (window.crypto?.getRandomValues) {
    window.crypto.getRandomValues(buffer);
    return buffer[0] % 1000000000;
  }
  return Math.floor(Math.random() * 1000000000);
}

// 让接缝检查区的显示状态与开关保持一致。
function syncSeam() {
  els.seamSection.classList.toggle("is-open", state.seamOpen);
  els.seamToggle.checked = state.seamOpen;
}

// 加载服务配置，结合网址参数初始化控件并请求首次预览。
async function init() {
  try {
    const config = await api("/api/config");
    state.config = config;
    const params = new URLSearchParams(window.location.search);
    const querySeed = params.get("seed");
    const queryMode = params.get("mode");
    state.material = config.materials.find(m => m.id === params.get("material") && m.status === "ready")?.id || config.defaults.material;
    state.seed = querySeed !== null && /^\d+$/.test(querySeed) ? Number(querySeed) : config.defaults.seed;
    state.mode = queryMode && config.modes.some((mode) => mode.id === queryMode) ? queryMode : config.defaults.mode;
    state.seamOpen = params.get("seam") === "1";
    const requestedSize = Number(params.get("size"));
    state.previewSize = currentModel().hd_available && requestedSize !== 128 ? 512 : 128;

    renderMaterial(config.materials);
    setModelStatus(currentModel());
    renderReference();
    els.seed.value = String(state.seed);
    $$('input[name="mode"]').forEach((input) => { input.checked = input.value === state.mode; });
    updateModeNote();
    syncSeam();
    await generate(params.get("compare") === "1" && currentModel().available);
  } catch (error) {
    showToast(error.message || "页面初始化失败。");
    els.backendBanner.classList.add("is-warning");
    els.backendBanner.textContent = "无法连接本地服务，请确认 app.py 仍在运行。";
  }
}

// 提交当前设置生成贴图，避免表单刷新页面。
els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  generate();
});
// 更换随机种子并生成新的纹理。
els.randomSeed.addEventListener("click", () => {
  els.seed.value = String(randomSeed());
  generate();
});
// 切换材质时检查新模型可用的预览尺寸。
els.material.addEventListener("change", async () => {
  const material = state.config.materials.find(item => item.id === els.material.value);
  if (material?.status !== "ready") return;
  const model = material.model ?? state.config.model;
  const size = model.hd_available ? (currentModel().hd_available ? state.previewSize : 512) : 128;
  await generate(state.compare && model.available, size, material.id);
  // 只有成功生成后才更新材质和对应的导出链接。
  els.material.value = state.material;
  if (state.compare && state.material === material.id) state.previewSize = size;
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

// 并排展示裁剪、零填充和循环填充三组图片与接缝测量值。
function renderComparison() {
  const result = state.result;
  if (!result?.comparison.length) return;
  $("#comparisonSeed").textContent = `种子 ${result.seed} · 统一使用 128 × 128 原版，关闭超分辨率增强。两版生成器使用相同噪声。`;
  const grid = $("#comparisonGrid");
  grid.replaceChildren();
  const labels = {crop: "A　直接裁剪", zeros: "B　普通零填充", circular: "C　循环填充"};
  // 保留指定小数位，纹理不足时显示提示而非零分。
  const format = (n, digits=2) => n === null ? "无纹理" : n.toFixed(digits);
  for (const row of result.comparison) {
    const card = document.createElement("article");
    const m = row.metrics;
    // 将指定方向的接缝差、内部差和二者比值排成一行。
    const axis = (d) => [format(m["seam_"+d]), format(m["internal_"+d]), format(m["ratio_"+d], 3)].join(" / ");
    card.innerHTML = `<h3>${labels[row.mode]}</h3><img alt="${labels[row.mode]}">
      <dl><div><dt>左右</dt><dd>${axis("x")}</dd></div>
          <div><dt>上下</dt><dd>${axis("y")}</dd></div>
          <div><dt>对比度 σ</dt><dd>${format(m.contrast)}</dd></div>
          <div><dt>接缝偏差</dt><dd>${format(m.deviation, 4)}</dd></div></dl>`;
    card.querySelector("img").src = row[state.view];
    grid.append(card);
  }
}

for (const tab of [$("#previewTab"), $("#compareTab")]) {
  tab.addEventListener("click", () => {
    const compare = tab.id === "compareTab";
    if (compare !== state.compare) generate(compare);
  });
}
for (const button of els.sizes) {
  button.addEventListener("click", () => {
    const size = Number(button.dataset.size);
    if (size !== state.previewSize) generate(false, size);
  });
}
for (const button of $$("#comparisonViews button")) {
  button.addEventListener("click", () => {
    state.view = button.dataset.view;
    for (const b of $$("#comparisonViews button")) b.setAttribute("aria-pressed", String(b === button));
    renderComparison();
  });
}

init();
