"use strict";

// 提供几何策略说明和带已知结构的本地示例图。
const structureOptions = (() => {
  const names = {
    texture:"自然纹理", pretrained:"预训练微调", compact:"小块拼接", multiscale:"多尺度拼接", directional:"沿纹路扩图", periodic:"周期排列",
    linear:"直线平移", road:"直路延续", curve:"弯道延续", junction:"路口延续",
    wave:"S 形弯道", crossing:"斜交路口", tracks:"沿斜线拼接", lanes:"道路出口引导",
    pattern:"重复图案", grid:"规则格纹", paving:"透视铺砖", skew:"斜向重复", wrap:"完整贴图平铺"
  };
  const kinds = {...names, horizontal:"横向长纹", vertical:"纵向长纹", grass:"草地类纹理",
    gravel:"碎石类纹理", texture:"自然颗粒", flat:"低对比纹理"};
  // 判断本次扩充是否实际采用了几何延续策略。
  function geometric(job) {
    return ["periodic", "linear", "road", "curve", "junction", "wave", "crossing",
            "pattern", "grid", "paving", "skew", "wrap"].includes(job?.strategy);
  }

  // 将后端识别结果转换为方法说明，指出未识别时使用的纹理扩充。
  function label(job) {
    if (job.strategy === "wrap") return names.wrap;
    if (job.strategy === "skew") return "斜向重复 · 双向平移";
    if (job.strategy === "paving") return "透视铺砖 · 沿两组砖缝延伸";
    if (job.strategy === "pattern" || job.strategy === "grid") return names[job.strategy] + " · " + job.period.join(" × ") + " px";
    if (job.strategy === "directional") return (job.axis === "x" ? "横向" : "纵向") + "纹路延续";
    if (job.strategy === "multiscale") return "AI 多尺度拼接";
    if (["compact", "pretrained", "wave", "crossing", "tracks", "lanes"].includes(job.strategy)) return names[job.strategy];
    if (job.strategy === "periodic") return "砖格周期 " + job.period.join(" × ");
    if (job.strategy === "linear") return "直线步长 (" + job.vector.join(", ") + ")";
    if (job.strategy === "road") return "带噪直路 · 宽 " + job.band_width + " px";
    if (job.strategy === "curve") return "弯道 · " + (job.axis === "x" ? "横向" : "纵向") + "延续";
    if (job.strategy === "junction") return job.arms === 3 ? "丁字路口" : "十字路口";
    return job.mode === "structure" ? "未检出规则结构 · AI 纹理" : "AI 纹理";
  }

  // 在浏览器中绘制指定类型的道路或砖墙示例，返回可上传的 PNG 数据。
  function sample(type) {
    const c = document.createElement("canvas");
    c.width = 320;
    c.height = 224;
    const ctx = c.getContext("2d");
    if (type === "wood") {
      // 弯曲纤维、细小颗粒和不均匀光照组成的合成样本。
      c.width = 480;
      c.height = 320;
      const frame = ctx.createImageData(c.width, c.height);
      let seed = 716;
      const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296 - .5);
      const lines = Array.from({length: 400}, () => random()*12);
      for (let y = 0; y < c.height; y++) {
        for (let x = 0; x < c.width; x++) {
          const u = (x-210)/240, v = (y-135)/160;
          const t = y - 7*u*u - 4*u*v + 1.3*Math.sin(.021*x + .017*y);
          const fiber = Math.sin(t*.078 + .65*Math.sin(t*.11));
          const grain = 9*Math.cos(t*.67) - 34*Math.pow(Math.abs(fiber), 16) + lines[Math.floor(t)+40];
          const light = 18 - 27*u*u - 12*v + grain + random()*5;
          const i = 4*(y*c.width+x);
          frame.data.set([175+light, 133+light*.88, 88+light*.65, 255], i);
        }
      }
      ctx.putImageData(frame, 0, 0);
    } else if (type === "road") {
      // Integer slope vector (2,1), dashed divider with an eight-pixel period.
      for (let x = 0; x < c.width; x++) {
        const y = 32 + Math.floor(x/2);
        ctx.fillStyle = "#829560";
        ctx.fillRect(x, 0, 1, c.height);
        for (const [half, color] of [[26,"#677946"],[23,"#c1ae84"],[20,"#55595d"],
                                      [18,"#ebe1bf"],[16,"#62676a"]]) {
          ctx.fillStyle = color;
          ctx.fillRect(x, y-half, 1, half*2+1);
        }
        if (x%8 < 5) {
          ctx.fillStyle = "#f0be67";
          ctx.fillRect(x, y-1, 1, 3);
        }
      }
    } else if (["noisy", "curve", "junction"].includes(type)) {
      const frame = ctx.createImageData(c.width, c.height);
      let seed = 42;
      // 用固定初值产生可复现的颗粒扰动，保证演示样本一致。
      function grain() {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        return (seed >>> 27) - 16;
      }
      for (let y = 0; y < c.height; y++) {
        for (let x = 0; x < c.width; x++) {
          const path = type === "curve" ? Math.abs(y - 86 - (x - 158)**2/240) <= 11 :
            type === "junction" ? Math.abs(y - 105) <= 12 || (y > 105 && Math.abs(x - 170) <= 10) :
            Math.abs(3*y + x - 496) <= 43;
          const delta = grain() + grain();
          const i = 4*(y*c.width + x);
          frame.data[i] = (path ? 202 : 75) + delta;
          frame.data[i+1] = (path ? 169 : 114) + delta;
          frame.data[i+2] = (path ? 110 : 65) + delta;
          frame.data[i+3] = 255;
        }
      }
      ctx.putImageData(frame, 0, 0);
    } else {
      ctx.fillStyle = "#523c34";
      ctx.fillRect(0, 0, c.width, c.height);
      for (let y = 0; y < c.height; y += 18) {
        for (let x = y%36 ? -18 : 0; x < c.width; x += 36) {
          ctx.fillStyle = "#954f3b";
          ctx.fillRect(x+1,y+1,34,16);
          ctx.fillStyle = y%36 ? "#c57451" : "#b96145";
          ctx.fillRect(x+2,y+2,32,13);
          ctx.fillStyle = "#e39868";
          ctx.fillRect(x+2,y+2,32,2);
          ctx.fillRect(x+2,y+4,2,10);
          ctx.fillStyle = "#a4533c";
          ctx.fillRect(x+21,y+10,8,2);
          ctx.fillRect(x+18,y+11,3,2);
        }
      }
    }
    return new Promise((resolve, reject) => c.toBlob(
      blob => blob ? resolve(blob) : reject(new Error("示例生成失败。")), "image/png"));
  }
  return {geometric, label, sample, names, kinds};
})();
