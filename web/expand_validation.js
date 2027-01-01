"use strict";

// 管理已知中心、滑动对照、误差图和验证分数的显示。
const validationView = (() => {
  // 通过编号获取验证视图中的控件。
  const get = id => document.getElementById(id);
  const layer = get("validationLayer");
  const methods = [["tile", "直接平铺"], ["mirror", "镜像扩充"], ["ai", "AI 扩充"]];
  const fields = ["mae", "color", "gradient", "seam", "repeat"];
  const captions = {
    mask: "仅中心用于训练。斜线区域保留到生成后评分。",
    split: "拖动滑块查看同一位置。虚线内为训练区，中心像素已校验。",
    ai: "还原后的整张地图，导出 PNG 不含标记。",
    error: "深绿表示误差小，亮黄表示误差大。灰色中心不计分，外围像素误差达到 100 时最亮。"
  };
  let mode = "split";

  // 按后端的取整规则计算中心样本尺寸与位置。
  function geometry([width, height]) {
    const w = Math.floor(width / 2), h = Math.floor(height / 2);
    return {width, height, left:Math.floor((width-w)/2), top:Math.floor((height-h)/2), w, h};
  }

  // 按滑块百分比同步裁剪原图覆盖层并移动分隔线。
  function slide() {
    const x = get("splitPosition").value;
    layer.style.clipPath = "inset(0 " + (100-x) + "% 0 0)";
    get("divider").style.left = x + "%";
  }
  get("splitPosition").oninput = slide;

  // 绘制中心掩码、原图对照层或外围误差热图，已知中心不计入误差。
  function paint(view, p) {
    layer.width = p.width;
    layer.height = p.height;
    const ctx = layer.getContext("2d", {willReadFrequently:true});
    const {left, top, w, h} = p;
    layer.style.clipPath = "";
    if (view === "mask") {
      ctx.drawImage(get("source"), left,top,w,h, left,top,w,h);
      return;
    }
    ctx.drawImage(get("source"), 0, 0);
    if (view === "split") {
      slide();
      return;
    }
    const truth = ctx.getImageData(0, 0, p.width, p.height);
    ctx.drawImage(get("result"), 0, 0);
    const pixels = ctx.getImageData(0, 0, p.width, p.height).data;
    const data = truth.data;
    for (let i = 0; i < pixels.length; i += 4) {
      const value = Math.min(1, (Math.abs(data[i]-pixels[i]) + Math.abs(data[i+1]-pixels[i+1]) +
        Math.abs(data[i+2]-pixels[i+2])) / 300);
      data[i] = 17 + 238*value;
      data[i+1] = 49 + 180*value;
      data[i+2] = 46 + 79*value;
    }
    ctx.putImageData(truth, 0, 0);
    ctx.fillStyle = "#d3d4ce";
    ctx.fillRect(left, top, w, h);
  }

  // 展示各方法的外围误差并标出最低值，提供评分表下载。
  function report(job) {
    const {scores, seed, size, plan} = job;
    const groups = scores.methods;
    const geometric = structureOptions.geometric(job);
    const extended = ["directional", "multiscale", "compact", "pretrained", "tracks", "lanes"].includes(job.strategy);
    const third = geometric ? "结构延续" : extended ? structureOptions.names[job.strategy] : null;
    const labels = methods.map(([key, name]) => [key, key === "ai" && third ? third : name]);
    const detector = scores.repeat_method === "sliding-8-v2" ? "逐像素滑窗" : "旧版固定网格";
    get("reportContext").textContent = (geometric ? "几何延续" : "种子 " + seed) + " · 仅评估外围 " +
      scores.pixels.toLocaleString("zh-CN") + " 个像素 · 原图外围重复率 " + scores.reference_repeat.toFixed(2) + "% · " + detector;
    const rows = get("scoreRows");
    rows.replaceChildren();
    for (const [key, name] of labels) {
      const row = rows.insertRow();
      const label = document.createElement("th");
      label.scope = "row";
      label.textContent = name;
      row.append(label);
      for (const field of fields) {
        const cell = row.insertCell();
        const value = groups[key][field];
        cell.textContent = value.toFixed(4);
        cell.classList.toggle("lowest", value === Math.min(...methods.map(([id]) => groups[id][field])));
      }
    }
    // 将方法、误差、模型和几何拟合信息导出为 CSV 文件。
    get("saveScores").onclick = () => {
      const table = [["方法","种子","原图宽","原图高","训练宽","训练高","外围像素数","原图外围重复率(%)",
        "像素误差","颜色分布差","梯度误差","接缝差","重复率差(百分点)","重复检测","模型版本","第三组策略","像素风保色",
        "已知区道路拟合IoU","截面宽度(px)","弯道延伸轴","路口出口数"]];
      for (const [id, name] of labels) {
        table.push([name, geometric ? "" : seed, plan.width, plan.height, ...size, scores.pixels, scores.reference_repeat,
          ...fields.map(field => groups[id][field]), detector,
          [geometric || job.strategy === "directional" ? "无需单图训练" : job.model_version ?? "ground-fill-v1",
           id === "ai" && job.refinement?.pixels ? job.refinement.version : ""].filter(Boolean).join(" + "),
          job.strategy ?? "texture", job.pixel ? "开启" : "关闭",
          id === "ai" ? job.fit_iou ?? "" : "", id === "ai" ? job.band_width ?? "" : "",
          id === "ai" ? job.axis ?? "" : "", id === "ai" ? job.arms ?? "" : ""]);
      }
      const csv = "\ufeff" + table.map(row => row.join(",")).join("\r\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], {type:"text/csv;charset=utf-8"}));
      a.download = "ground_validation_" + seed + "_" + (job.strategy ?? "texture") + (job.pixel ? "_pixel" : "") + ".csv";
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    };
  }

  // 按验证阶段和视图选项切换图层、说明、滑块与评分表。
  function draw(enabled, p, job) {
    const view = job ? mode : "mask";
    const split = enabled && view === "split";
    get("validationReport").hidden = !enabled || !job;
    get("splitControl").hidden = get("divider").hidden = !split;
    layer.hidden = !enabled || view === "ai";
    get("world").classList.toggle("validating", enabled);
    if (!enabled) return;
    for (const b of document.querySelectorAll("[data-validation-view]")) {
      b.disabled = !job && b.dataset.validationView !== "mask";
      b.setAttribute("aria-pressed", String(b.dataset.validationView === view));
    }
    get("result").hidden = !split && view !== "ai";
    get("source").hidden = true;
    get("original").hidden = view === "ai";
    get("originalLabel").hidden = split;
    get("details").textContent = captions[view];
    if (!layer.hidden) paint(view, p);
    if (job) report(job);
  }

  // 将验证视图恢复为居中滑动对照。
  function reset() {
    mode = "split";
    get("splitPosition").value = 50;
  }
  // 通过 select 记录下一次绘制时要使用的验证视图。
  return {geometry, draw, reset, select(value) { mode = value; }};
})();
