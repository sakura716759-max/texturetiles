"use strict";
// 按元素编号取得扩图页面控件。
const el = id => document.getElementById(id);
// 将符合条件的控件转换为数组。
const all = selector => Array.from(document.querySelectorAll(selector));
// 将宽度和高度格式化为页面尺寸说明。
const format = (w, h) => w + " × " + h;
const apiRoot = "/api/expand";
const state = { source: null, size: null, direction: "all", scale: 2, job: null, method: "texture",
                busy: false, objectUrl: null, mode: "outline", task: null, validate: false };
const stages = {prepare: "准备样本", detect: "检测周期与直线", probe: "识别纹理并试扩评分", train: "学习地面纹理", extend: "沿边缘扩充", restore: "修复接缝和细节",
                evaluate: "比对真实外围", done: "扩充完成", cancelled: "任务已取消", failed: "任务失败"};
// 判断任务是否使用随项目提供的演示结果。
const isDemo = id => id === "demo" || id === "validation-demo";
// 比较任务的扩充策略和保色选项是否与当前选择一致。
const settingsMatch = job => (job?.mode ?? "texture") === state.method && !!job?.pixel === el("pixel").checked;
// 判断任务是否已经结束，以便停止轮询。
const finished = job => ["done", "cancelled", "failed"].includes(job.stage);

// 查询任务状态或提交二进制数据，将服务错误转换为提示信息。
async function request(url, body) {
  const response = await fetch(url, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/octet-stream"}, body
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败。");
  return data;
}

// 显示错误说明，消息为空时隐藏提示区域。
function error(message = "") {
  el("error").textContent = message;
  el("error").hidden = !message;
}

// 根据任务状态切换输入、开始和取消控件。
function busy(on) {
  state.busy = on;
  el("inputs").disabled = on;
  el("start").hidden = on && !!state.task;
  el("start").disabled = on || !state.source;
  el("cancel").hidden = !el("start").hidden;
  el("cancel").disabled = false;
  if (!on) state.task = null;
}

// 按扩充方向与倍数计算画布和原图位置，验证模式改用中心裁剪布局。
function plan() {
  if (state.validate) return validationView.geometry(state.size);
  const [w, h] = state.size;
  const d = state.direction;
  const dx = ["up", "down"].includes(d) ? 0 : (state.scale - 1) * w;
  const dy = ["left", "right"].includes(d) ? 0 : (state.scale - 1) * h;
  return {width: w+dx, height: h+dy, left: d === "all" ? Math.floor(dx/2) : d === "left" ? dx : 0,
          top: d === "all" ? Math.floor(dy/2) : d === "up" ? dy : 0};
}

// 检查已完成任务能否用于当前设置，避免展示旧结果。
function matches() {
  const j = state.job;
  return j?.stage === "done" && settingsMatch(j) && Boolean(j.validation) === state.validate
    && (state.validate || (j.direction === state.direction && j.scale === state.scale))
    && el("seed").value !== "" && j.seed === Number(el("seed").value);
}

// 按预览区可用空间等比缩放画布，定位已知图像的边框。
function position() {
  if (!state.size) return;
  const p = plan();
  const [w, h] = state.validate ? [p.w, p.h] : state.size;
  const ratio = Math.min((el("board").clientWidth - 36) / p.width, (el("board").clientHeight - 36) / p.height);
  Object.assign(el("world").style, {width: p.width*ratio + "px", height: p.height*ratio + "px"});
  Object.assign(el("original").style, {left: 100*p.left/p.width + "%", top: 100*p.top/p.height + "%",
    width: 100*w/p.width + "%", height: 100*h/p.height + "%"});
  el("original").classList.toggle("tiny", w*ratio < 60 || h*ratio < 40);
}

// 试扩只用本次可见的样本，和真正的外围验证分开展示。
function showSelection(job) {
  const test = job?.selection;
  el("selection").hidden = !test;
  if (!test) return;
  const {names, kinds} = structureOptions;
  el("selectionTitle").textContent = kinds[test.kind] + " · 已选" + names[test.chosen] +
    "（" + test.candidates.length + " 项对比）";
  el("selectionScope").textContent = "从已知区域内截取 " + format(...test.size) + " 像素，用中心 " +
    format(...test.center) + " 像素试扩。临时模型各训练 " + test.steps + " 步，按留出的 " +
    test.pixels.toLocaleString("zh-CN") + " 个像素评分。" + (job.validation ? "未使用验证外围。" : "");
  const rows = el("candidateRows");
  rows.replaceChildren();
  for (const candidate of test.candidates) {
    const row = rows.insertRow();
    const chosen = candidate.method === test.chosen;
    row.classList.toggle("chosen", chosen);
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = names[candidate.method] + (chosen ? " · 已选" : candidate.rejected ? " · 复核未通过" : "") +
      (candidate.road_iou == null ? "" : " · 试扩路面重合度 " + (100*candidate.road_iou).toFixed(1) + "%") +
      (candidate.edge_check ? " · 完整输入对边匹配，单独判定" : "");
    row.append(th);
    for (const key of ["error", "mae", "structure", "color", "gradient", "seam", "continuity", "repeat"]) {
      row.insertCell().textContent = candidate[key] == null ? "—" :
        candidate[key].toFixed(key === "error" ? 4 : 2) + (key === "repeat" ? " 个百分点" : "");
    }
  }
}

// 根据当前模式同步原图、扩充结果、验证视图及导出控件。
function draw() {
  el("compareMaps").disabled = state.busy || !matches() || !el("result").naturalWidth;
  if (!state.size) return;
  const p = plan();
  const ready = matches();
  const mode = ready ? state.mode : "original";
  const job = state.job;
  const validate = state.validate;
  const structure = state.method === "structure";
  const auto = state.method === "auto";
  const geometric = ready && structureOptions.geometric(job);
  const pixel = el("pixel").checked;
  document.body.classList.toggle("pixel-art", pixel);
  el("predictionLabel").textContent = document.querySelector('[data-validation-view="ai"]').textContent =
    geometric ? "结构还原" : ready && job.strategy === "directional" ? "纹路还原" :
      (structure || auto) && !ready ? "还原图" : "AI 还原";
  for (const b of all("[data-method-mode]")) {
    b.setAttribute("aria-pressed", String(state.method === b.dataset.methodMode));
  }
  el("styleNote").textContent = (auto ? "先在图内试扩，比较纹理拼接、花砖透视、斜纹、格子和道路的延续效果。" :
    state.method === "pretrained" ? "使用 Poly Haven 的 64 张 CC0 纹理预训练，再用当前图片在本机微调。适合砂石、草地等自然纹理。" :
    structure ? "优先延续砖格、透视铺砖、重复图案和简单道路，无法识别时使用 AI 纹理。" :
    "多尺度训练，按纹理和边缘选块。") + (pixel ? "只取样本原色，关闭平滑。" :
      auto || state.method === "pretrained" ? "装有接缝模型时，按需保留原样、调色或用 GAN 修复新增区域。" : "");
  el("dirTitle").hidden = el("directions").hidden = el("scaleControl").hidden = validate;
  el("validationIntro").hidden = el("centerInfo").hidden = el("validationModes").hidden = !validate;
  el("modes").hidden = validate;
  el("previewTitle").textContent = validate ? "自我验证" : "扩充预览";
  el("originalLabel").textContent = validate ? "训练区" : "原图";
  el("originalLabel").hidden = false;
  el("sizeLabel").textContent = validate ? "原图尺寸" : "输出尺寸";
  if (validate) el("centerSize").textContent = format(p.w, p.h);
  for (const button of all("[data-task]")) {
    button.setAttribute("aria-pressed", String(validate === (button.dataset.task === "validate")));
  }
  if (job?.stage === "done" && settingsMatch(job) && Boolean(job.validation) === validate) el("stage").textContent = (ready ? "" : "上次") +
    (job.validation ? "验证完成" : "扩充完成");
  for (const key of ["scale", "direction", "view"]) {
    for (const button of all("[data-" + key + "]")) {
      const active = key === "view" ? mode : String(state[key]);
      button.setAttribute("aria-pressed", String(active === button.dataset[key]));
      if (key === "view") button.disabled = !ready && button.dataset.view !== "original";
    }
  }
  position();
  el("result").hidden = mode === "original";
  el("original").hidden = mode === "full";
  el("source").hidden = mode !== "original";
  el("dimensions").textContent = format(p.width,p.height) + " px";
  const input = validate ? format(p.w,p.h) : format(...state.size);
  el("summary").textContent = input + " → " + format(p.width,p.height) + " px";
  el("tag").textContent = ready ? (isDemo(job.id) ? "草地示例" : structureOptions.label(job)) :
    state.task ? "进行中" : "范围预览";
  el("details").textContent = ready ? "原图像素已校验 · 导出的 PNG 不含标记" :
    "斜线标出待扩充区域，原图保持不变。";
  if (ready && job.refinement?.pixels) {
    const actions = job.refinement.actions;
    el("details").textContent = "原图像素已校验 · " +
      (actions.gan + actions.light ? "GAN 接缝修复" : "接缝色调校正") +
      " · 策略模型选取 " + (actions.gan + actions.light + actions.tone) + " 处";
  }
  if (validate) el("start").textContent = ready ? "再次验证" : "开始自我验证";
  else if (auto) el("start").textContent = ready ? "再次智能扩图" : "智能优选并扩图";
  else if (structure) el("start").textContent = ready ? "再次扩图" : "检测结构并扩图";
  else el("start").textContent = ready && !isDemo(job.id) ? "换个种子再扩图" : "开始训练并扩图";
  validationView.draw(validate, p, ready ? job : null);
  showSelection(ready ? job : null);
  el("export").hidden = !ready;
  if (ready) el("export").href = apiRoot + "/" + job.id + "/export";
  const large = Math.max(p.width,p.height) > 4096 || p.width*p.height > 4194304;
  const small = validate && Math.min(...state.size) < 128;
  el("start").disabled = state.busy || !state.source || large || small;
  if (small) error("自我验证要求图片宽高均至少 128 像素。请换图或切回常规扩充。");
  if (large) error("输出最长边上限 4096 像素，面积上限 419 万像素。请降低倍数或换小图。");
}

// 更新任务阶段、进度和训练损失曲线。
function readings(job) {
  const values = job?.loss ?? [];
  const done = job?.stage === "done";
  el("stage").textContent = job ? stages[job.stage] : "等待开始";
  el("percent").textContent = job ? Math.floor(job.fraction*100) + "%" : "";
  el("device").textContent = job?.device ? (job.device === "cuda" ? "GPU · CUDA" : "CPU") : "";
  el("progress").value = job?.fraction ?? 0;
  el("lossPanel").hidden = !values.length;
  if (done && job.strategy === "directional") {
    el("trainingNote").textContent = structureOptions.label(job) + " · " + job.seconds + " 秒。" +
      (job.pixel ? "沿纹路选取原色像素。" : "分别估计光照和纹理，沿局部方向延伸。") + "正式扩图无需训练。";
    return;
  }
  if (done && structureOptions.geometric(job)) {
    if (job.fit_iou != null) {
      const description = job.strategy === "curve" ? "沿二次曲线延伸，远处转为切线。" :
        job.strategy === "wave" ? "根据可见弯道估计波长并延伸中心线。" :
        ["junction", "crossing"].includes(job.strategy) ? "沿已有的 " + job.arms + " 个出口延伸。" :
        "按方向 (" + job.vector.join(", ") + ") 延伸。";
      el("trainingNote").textContent = description +
        "路面和背景分别取色，无需训练。已知区拟合度 " + (job.fit_iou*100).toFixed(1) +
        "%，该数值只描述已知区域。";
      return;
    }
    el("trainingNote").textContent = structureOptions.label(job) + " · " + job.seconds +
      " 秒。正式扩图使用几何延续，无需训练。";
    return;
  }
  if (values.length) {
    const [step, loss] = values.at(-1);
    el("step").textContent = step + " / " + job.steps + " 步";
    el("loss").textContent = "Loss " + loss.toFixed(4);
    const ys = values.map(v => v[1]);
    const min = Math.min(...ys), range = Math.max(1e-6, Math.max(...ys)-min);
    const points = values.map(([x,y]) => [300*x/job.steps, 51-47*(y-min)/range].join(","));
    el("trace").setAttribute("points", points.join(" "));
  }
  el("trainingNote").textContent = done ?
    (isDemo(job.id) ? "示例训练记录" : job.cached ? "已复用权重，曲线来自首次训练" : "已保存专属权重") +
      (job.model_version === "ground-fill-transfer-v1" ? " · 预训练微调" : job.model_version === "ground-fill-v2" ? " · 多尺度训练" : " · 旧版单尺度") +
      " · " + (job.seconds ?? job.training_seconds) + " 秒" :
    job?.stage === "probe" ? "正在用样本的一部分试扩，临时模型不会覆盖正式权重。" :
    job && !finished(job) ? "任务在本机运行，刷新此页可恢复进度。" :
    state.method === "auto" ? "先比较试扩误差，只有选中纹理模型才需要正式训练。" :
    state.method === "pretrained" ? "首次微调 64 步，相同图片可复用权重。图片只在本机处理。" :
    state.method === "structure" ? "识别出几何结构时直接延续，结果不受种子影响。" :
    "首次扩图会进行 500 步多尺度训练。相同图片可复用权重。";
}

// 检查文件类型与尺寸，载入原图并释放旧预览地址。
async function selectSource(blob, name) {
  if (blob.size > 12*1024*1024) throw new Error("请选择 12 MB 以内的图片。");
  if (!["image/png","image/jpeg","image/webp"].includes(blob.type)) throw new Error("仅支持 PNG、JPEG 和 WebP。");
  const url = URL.createObjectURL(blob);
  const check = new Image();
  check.src = url;
  try {
    await check.decode();
    const {naturalWidth:w, naturalHeight:h} = check;
    if (Math.min(w,h)<64 || Math.max(w,h)>2048) throw new Error("请截取一块地面，每边需在 64 到 2048 像素之间。");
    state.size = [w,h];
  } catch (e) {
    URL.revokeObjectURL(url);
    throw new Error(e.name === "EncodingError" ? "无法读取图片，请更换文件。" : e.message);
  }
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = url;
  state.source = blob;
  state.job = null;
  el("filename").textContent = name + " · " + format(...state.size);
  document.querySelectorAll(".samples button").forEach(button =>
    button.setAttribute("aria-pressed", String(button.textContent === name)));
  el("thumb").src = el("source").src = url;
  await el("source").decode();
  el("thumb").hidden = false;
  state.mode = "outline";
  validationView.reset();
  readings(null);
}

// 统一处理上传图和示例图，应用预设方法后刷新页面。
async function choose(getBlob, name, preset = "auto") {
  if (state.busy) return;
  busy(true);
  error();
  try {
    await selectSource(await getBlob(), name);
    state.method = preset;
    el("pixel").checked = preset === "structure";
    readings(null);
    history.replaceState(null, "", state.validate ? "/expand?validate=1" : "/expand");
  } catch (e) { error(e.message); }
  finally { busy(false); draw(); }
}

// 轮询后台任务至结束，成功后解码结果及验证所需的原图。
async function poll(job) {
  state.task = job.id;
  busy(true);
  state.job = finished(job) ? null : job;
  state.mode = "outline";
  validationView.reset();
  draw();
  while (!finished(job)) {
    readings(job);
    await new Promise(resolve => setTimeout(resolve, 350));
    job = await request(apiRoot + "/" + state.task);
  }
  readings(job);
  if (job.stage === "done") {
    el("result").src = apiRoot + "/" + job.id + "/map.png";
    // Compare with the server's decoded RGB master, including EXIF orientation.
    if (job.validation) el("source").src = apiRoot + "/" + job.id + "/original.png";
    await Promise.all([el("result").decode(), el("source").decode()]);
  } else if (job.stage === "failed") error(job.message);
  state.job = job;
}

// 按任务编号恢复原图与参数，继续跟踪任务或直接打开对照页。
async function openJob(id) {
  const compare = new URLSearchParams(location.search).get("compare") === "1";
  busy(true);
  error();
  try {
    const job = await request(apiRoot + "/" + id);
    const original = await fetch(apiRoot + "/" + id + "/original.png");
    await selectSource(await original.blob(), isDemo(id) ? "草地" : "本地样本");
    state.validate = Boolean(job.validation);
    state.method = job.mode ?? "texture";
    el("pixel").checked = !!job.pixel;
    state.direction = job.direction;
    state.scale = job.scale;
    el("seed").value = job.seed;
    history.replaceState(null, "", isDemo(id) ? (state.validate ? "/expand?validate=1" : "/expand") : "/expand?job=" + job.id);
    await poll(job);
  } catch (e) { error(e.message + " 可重新选择图片或刷新页面。"); }
  finally { busy(false); draw(); }
  if (compare && !el("compareMaps").disabled) showComparison();
}

// 确认当前参数与结果相符后打开三组扩图对照。
function showComparison() {
  if (state.busy || !matches()) return;
  try {
    mapComparison.open(state.job, el("result"));
  } catch (e) {
    error("对照图加载失败，请刷新任务页重试。" + e.message);
  }
}

el("compareMaps").onclick = showComparison;

// 在普通扩充和中心留出验证之间切换，演示样本可直接恢复对应任务。
for (const button of all("[data-task]")) button.onclick = () => {
  const validate = button.dataset.task === "validate";
  if (state.busy || state.validate === validate) return;
  if (isDemo(state.job?.id) && settingsMatch(state.job) && Number(el("seed").value) === state.job.seed) {
    return openJob(validate ? "validation-demo" : "demo");
  }
  state.validate = validate;
  validationView.reset();
  error();
  readings(settingsMatch(state.job) && Boolean(state.job?.validation) === validate ? state.job : null);
  draw();
};
for (const button of all("[data-validation-view]")) button.onclick = () => {
  validationView.select(button.dataset.validationView);
  draw();
};

// 生成不同于当前值的种子，并刷新结果可用状态。
function shuffle() {
  const seed = Number(el("seed").value);
  let next = crypto.getRandomValues(new Uint32Array(1))[0] % 1000000000;
  el("seed").value = next === seed ? next+1 : next;
  error();
  draw();
}

// 提交图片及扩充参数，将任务编号写入网址并跟踪生成进度。
el("settings").addEventListener("submit", async event => {
  event.preventDefault();
  if (state.busy || !state.source) return;
  if (!state.validate && ["texture", "pretrained"].includes(state.method) && matches() && !isDemo(state.job.id)) shuffle();
  const params = new URLSearchParams({seed:el("seed").value});
  params.set("mode", state.method);
  params.set("pixel", el("pixel").checked ? "1" : "0");
  if (state.validate) params.set("validate", "1");
  else {
    params.set("direction", state.direction);
    params.set("scale", state.scale);
  }
  busy(true);
  error();
  try {
    const job = await request(apiRoot + "?" + params, state.source);
    history.replaceState(null, "", "/expand?job=" + job.id);
    await poll(job);
  } catch (e) { error(e.message); }
  finally { busy(false); draw(); }
});

// 请求取消当前任务，等待后台确认结束。
el("cancel").onclick = async () => {
  el("cancel").disabled = true;
  try { await request(apiRoot + "/" + state.task + "/cancel", ""); }
  catch (e) { if (state.busy) error(e.message); }
};
el("upload").onclick = () => el("file").click();
// 读取选中的本地文件，并允许用户再次选择同一文件。
el("file").onchange = () => {
  const file = el("file").files[0];
  if (file) choose(() => file, "上传图片");
  el("file").value = "";
};
el("upload").ondragover = event => {event.preventDefault(); el("upload").classList.add("hover");};
el("upload").ondragleave = () => el("upload").classList.remove("hover");
// 接收拖入的第一张图片并按普通上传流程处理。
el("upload").ondrop = event => {
  event.preventDefault();
  el("upload").classList.remove("hover");
  const file = event.dataTransfer.files[0];
  if (file) choose(() => file, "上传图片");
};
el("grass").onclick = () => openJob(state.validate ? "validation-demo" : "demo");
el("wood").onclick = () => choose(() => structureOptions.sample("wood"), "木纹");
el("gravel").onclick = () => choose(async () => (await fetch("/media/reference/gravel_reference.jpg")).blob(), "碎石", "texture");
for (const [id, label] of [["road","道路"],["brick","砖墙"],["noisy","带噪直路"],["curve","弯道"],["junction","丁字路口"]]) {
  el(id).onclick = () => choose(() => structureOptions.sample(id), label, "structure");
}
// 切换策略或保色设置后重置验证视图，隐藏不匹配的结果。
function changeMethod() {
  error();
  readings(matches() ? state.job : null);
  validationView.reset();
  draw();
}
el("pixel").onchange = changeMethod;
for (const b of all("[data-method-mode]")) b.onclick = () => {
  state.method = b.dataset.methodMode;
  changeMethod();
};
el("shuffle").onclick = shuffle;
el("seed").oninput = () => { error(); draw(); };
for (const b of all("[data-direction],[data-scale],[data-view]")) b.onclick = () => {
  if (b.dataset.direction) state.direction = b.dataset.direction;
  if (b.dataset.scale) state.scale = Number(b.dataset.scale);
  if (b.dataset.view) state.mode = b.dataset.view;
  else error();
  draw();
};
new ResizeObserver(position).observe(el("board"));
const params = new URLSearchParams(location.search);
const id = params.get("job");
openJob(/^[0-9a-f]{32}$/.test(id) ? id : params.get("validate") === "1" ? "validation-demo" : "demo");
