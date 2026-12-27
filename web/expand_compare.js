"use strict";

// All three methods share the saved job's coordinate system and decoded RGB pixels.
const mapComparison = (() => {
  const get = id => document.getElementById(id);
  const names = {all:"四周", left:"左侧", right:"右侧", up:"上方", down:"下方"};
  const methods = [
    ["tile", "直接平铺", "沿原图边界重复铺设同一张图。"],
    ["mirror", "镜像扩充", "相邻块交替翻转，可观察对称纹路。"],
    ["ai", "AI 扩充", "模型预测边缘，匹配纹理块并修复接缝。"],
  ];
  let job, rows = [], edges = [], view;

  function canvas(w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    return c;
  }

  function baseline(source, plan, mirror) {
    const {width, height, left, top} = plan;
    const w = source.width, h = source.height;
    const map = canvas(width, height);
    const ctx = map.getContext("2d", {willReadFrequently:true});
    ctx.imageSmoothingEnabled = false;
    // Keep tile (0, 0) anchored to the unmodified rectangle, including odd sizes.
    for (let j = Math.floor(-top/h); top+j*h < height; j++) {
      for (let i = Math.floor(-left/w); left+i*w < width; i++) {
        const flipX = mirror && i%2 !== 0;
        const flipY = mirror && j%2 !== 0;
        ctx.setTransform(flipX ? -1 : 1, 0, 0, flipY ? -1 : 1,
          left + i*w + (flipX ? w : 0), top + j*h + (flipY ? h : 0));
        ctx.drawImage(source, 0, 0);
      }
    }
    ctx.resetTransform();
    return map;
  }

  function diff(data, a, b) {
    return Math.abs(data[a] - data[b]) + Math.abs(data[a+1] - data[b+1]) +
           Math.abs(data[a+2] - data[b+2]);
  }

  function boundaries(source, p) {
    const w = source.width, h = source.height;
    const pixels = source.getContext("2d").getImageData(0, 0, w, h).data;
    let dx = 0, dy = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = 4*(y*w+x);
        if (x) dx += diff(pixels, i, i-4);
        if (y) dy += diff(pixels, i, i-4*w);
      }
    }
    const acrossX = dx / (3*(w-1)*h), acrossY = dy / (3*(h-1)*w);
    const right = p.left+w, bottom = p.top+h;
    return [
      {name:"right", vertical:true, at:right, outer:p.width-right},
      {name:"left", vertical:true, at:p.left, outer:p.left},
      {name:"up", vertical:false, at:p.top, outer:p.top},
      {name:"down", vertical:false, at:bottom, outer:p.height-bottom},
    ].filter(e => e.outer > 0).map(e => ({
      ...e, start:e.vertical ? p.top : p.left, length:e.vertical ? h : w,
      internal:e.vertical ? acrossX : acrossY,
    }));
  }

  // Only compare the immediate join of the original and generated areas.
  function measure(map, e) {
    const ctx = map.getContext("2d");
    const pixels = e.vertical ? ctx.getImageData(e.at-1, e.start, 2, e.length).data :
      ctx.getImageData(e.start, e.at-1, e.length, 2).data;
    let total = 0;
    for (let i = 0; i < e.length; i++) {
      const a = i * (e.vertical ? 8 : 4);
      total += diff(pixels, a, a + (e.vertical ? 4 : 4*e.length));
    }
    const seam = total / (3*e.length);
    return [seam, e.internal, e.internal ? Math.abs(seam / e.internal - 1) : null];
  }

  function drawPreview(target, map, edge) {
    const p = job.plan, [w, h] = job.size;
    let region = [0, 0, p.width, p.height];
    if (edge) {
      const half = Math.min(64, edge.outer, edge.vertical ? w : h, Math.floor(edge.length*.3));
      const corner = edge.start + Math.round((edge.length-2*half)*get("edgePosition").value/100);
      const start = edge.at-half;
      region = edge.vertical ? [start,corner,2*half,2*half] : [corner,start,2*half,2*half];
      get("cropSize").value = 2*half + " × " + 2*half + " px";
    }
    const ratio = 960 / Math.max(region[2], region[3]);
    target.width = Math.round(region[2]*ratio);
    target.height = Math.round(region[3]*ratio);
    const ctx = target.getContext("2d");
    const W = target.width, H = target.height;
    ctx.imageSmoothingEnabled = !edge && !job.pixel;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(map, ...region, 0, 0, W, H);
    if (edge) {
      // Pointers stop at the frame, keeping both sides visible at the join.
      ctx.translate(W/2, H/2);
      if (!edge.vertical) ctx.rotate(Math.PI/2);
      for (const sign of [-1,1]) {
        ctx.fillStyle = "#fff7dc";
        ctx.strokeStyle = "#253a2d";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(-22,sign*480);
        ctx.lineTo(22,sign*480);
        ctx.lineTo(0,sign*443);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    } else if (get("compareOutline").checked) {
      const rect = [p.left*W/p.width,p.top*H/p.height,w*W/p.width,h*H/p.height];
      ctx.lineWidth = 6;
      ctx.strokeStyle = "rgba(18,32,22,.65)";
      ctx.strokeRect(...rect);
      ctx.setLineDash([14,8]);
      ctx.lineWidth = 4;
      ctx.strokeStyle = "white";
      ctx.strokeRect(...rect);
    }
  }

  function render() {
    const close = view === "seam";
    const index = get("compareEdge").selectedIndex;
    const edge = close ? edges[index] : null;
    get("edgeControls").hidden = !close;
    get("outlineControl").hidden = close;
    for (const b of document.querySelectorAll("[data-inspect]")) {
      b.setAttribute("aria-pressed", String(b.dataset.inspect === view));
    }
    for (const row of rows) {
      drawPreview(row.preview, row.map, edge);
      const measurements = close ? [row.values[index]] : row.values;
      row.cells.forEach((cell, col) => {
        const values = measurements.map(m => m[col]);
        const average = values.reduce((s, n) => s+n, 0)/values.length;
        cell.textContent = values.includes(null) ? "无纹理" : average.toFixed(col === 2 ? 4 : 2);
      });
    }
    const scope = close ? "箭头指向接缝。三组同步取景，数值按所选整条边计算。" :
      (get("compareOutline").checked ? "虚线标出原图。" : "") + "数值按原图与新增区域的交界边分别计算后取平均。";
    get("compareNote").textContent = scope +
      "接缝偏差是跨缝色差与原图同方向内部色差之比距 1 的绝对值，越接近 0 越自然。镜像会复制边缘像素，跨缝色差为 0 也可能有明显对称纹路。";
  }

  function download(c, label) {
    const suffix = (job.mode === "structure" ? "_structure" : "") + (job.pixel ? "_pixel" : "");
    const name = "ground_" + job.direction + "_" + job.scale + "x_" + job.seed + suffix + "_" + label + ".png";
    const alert = get("saveError");
    alert.hidden = true;
    c.toBlob(blob => {
      if (!blob) {
        alert.textContent = "无法导出 PNG，请重试。";
        alert.hidden = false;
        return;
      }
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = name;
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    }, "image/png");
  }

  function saveSheet() {
    const {width, height} = rows[0].preview;
    const imageHeight = Math.round(720*height/Math.max(width,height));
    const imageWidth = Math.round(720*width/Math.max(width,height));
    const sheet = canvas(2320, imageHeight+310);
    const ctx = sheet.getContext("2d");
    const caption = (text, x, y, size, bold=false) => {
      ctx.fillStyle = bold ? "#213d2b" : "#435a4b";
      ctx.font = (bold ? "bold " : "") + size + 'px "Microsoft YaHei", sans-serif';
      ctx.fillText(text, x, y);
    };
    ctx.fillStyle = "#f7f4eb";
    ctx.fillRect(0,0,sheet.width,sheet.height);
    const edge = get("compareEdge").value;
    const mode = view === "map" ? "完整地图" : names[edge] + "接缝特写 · " + get("cropSize").value + " · 位置 " + get("edgePosition").value + "%";
    caption("地图扩充 · 三组对照", 48, 62, 40, true);
    caption(get("compareInfo").textContent + "   /   " + mode, 48, 110, 25);
    rows.forEach((row, i) => {
      const x = 48 + i*752;
      caption(row.title, x, 174, 32, true);
      ctx.drawImage(row.preview, x+(720-imageWidth)/2, 196, imageWidth, imageHeight);
      const metrics = row.cells.map(cell => cell.previousElementSibling.textContent + " " + cell.textContent);
      caption(metrics.join("    "), x, imageHeight+246, 22);
    });
    caption("TextureTiles   /   接缝偏差越接近 0，边界的颜色变化越接近原图内部。", 48, imageHeight+288, 21);
    download(sheet, view === "map" ? "comparison" : "seam_" + edge + "_" + get("edgePosition").value);
  }

  function open(completed, image) {
    job = completed;
    const p = job.plan, [w, h] = job.size;
    if (image.naturalWidth !== p.width || image.naturalHeight !== p.height) {
      throw new Error("当前图片与任务尺寸不匹配。");
    }
    const ai = canvas(p.width, p.height);
    ai.getContext("2d", {willReadFrequently:true}).drawImage(image, 0, 0);
    // The server verifies the original pixels before publishing the completed PNG.
    // Use this rectangle so the browser never needs to decode the uploaded JPEG again.
    const source = canvas(w,h);
    source.getContext("2d").drawImage(ai, p.left,p.top,w,h, 0,0,w,h);
    edges = boundaries(source, p);
    get("compareEdge").replaceChildren(...edges.map(e => new Option(names[e.name], e.name)));
    get("compareEdge").disabled = edges.length === 1;
    get("edgePosition").value = 50;
    const task = job.validation ? "自我验证 · 中心训练区" : names[job.direction] + " " + job.scale + "×";
    const geometric = structureOptions.geometric(job);
    get("compareInfo").textContent = task + "   ·   " + w + " × " + h +
      " → " + p.width + " × " + p.height + " px   ·   " +
      (geometric ? structureOptions.label(job) : "AI 种子 " + job.seed) + (job.pixel ? " · 像素风" : "");
    rows = methods.map(([key, name, description], i) => {
      if (key === "ai" && geometric) {
        name = "结构延续";
        description = "按检测到的直线或砖格周期延伸，无需训练。";
      } else if (key === "ai" && job.pixel) {
        description = "模型预测边缘，拼接原色图块，保留硬边。";
      }
      const map = key === "ai" ? ai : baseline(source, p, key === "mirror");
      const card = get("mapGroup").content.firstElementChild.cloneNode(true);
      const letter = "ABC"[i];
      card.dataset.method = key;
      card.querySelector(".letter").textContent = letter;
      card.querySelector("h2").textContent = name;
      card.querySelector("p").textContent = description;
      const preview = card.querySelector("canvas");
      preview.setAttribute("aria-label", name + "地图预览");
      const button = card.querySelector(".saveGroup");
      button.setAttribute("aria-label", "导出" + name + "完整 PNG");
      button.onclick = () => download(map, key);
      return {card, map, preview, title:letter + "   " + name,
              cells:[...card.querySelectorAll("dd")], values:edges.map(e => measure(map, e))};
    });
    get("mapGroups").replaceChildren(...rows.map(row => row.card));
    view = "map";
    render();
    get("saveError").hidden = true;
    get("lab").hidden = true;
    get("mapComparison").hidden = false;
    const url = new URL(location.href);
    url.searchParams.set("compare","1");
    history.replaceState(null,"",url);
    get("compareTitle").focus({preventScroll:true});
    window.scrollTo({top:0, behavior:"instant"});
  }

  get("backToMap").onclick = () => {
    get("mapComparison").hidden = true;
    get("mapGroups").replaceChildren();
    rows = [];
    get("lab").hidden = false;
    const url = new URL(location.href);
    url.searchParams.delete("compare");
    history.replaceState(null,"",url);
    get("compareMaps").focus();
  };
  get("saveComparison").onclick = saveSheet;
  get("compareEdge").onchange = get("compareOutline").onchange = get("edgePosition").oninput = render;
  for (const button of document.querySelectorAll("[data-inspect]")) {
    button.onclick = () => { view = button.dataset.inspect; render(); };
  }
  return {open};
})();
