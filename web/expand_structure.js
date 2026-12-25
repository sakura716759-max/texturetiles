"use strict";

// The local fixtures have known continuations, so users can verify alignment
// without uploading private images or downloading third-party assets.
const structureOptions = (() => {
  function geometric(job) {
    return ["periodic", "linear", "road", "curve", "junction"].includes(job?.strategy);
  }

  function label(job) {
    if (job.strategy === "periodic") return "砖格周期 " + job.period.join(" × ");
    if (job.strategy === "linear") return "直线步长 (" + job.vector.join(", ") + ")";
    if (job.strategy === "road") return "带噪直路 · 宽 " + job.band_width + " px";
    if (job.strategy === "curve") return "弯道 · " + (job.axis === "x" ? "横向" : "纵向") + "延续";
    if (job.strategy === "junction") return job.arms === 3 ? "丁字路口" : "十字路口";
    return job.mode === "structure" ? "未检出规则结构 · AI 纹理" : "AI 纹理";
  }

  function sample(type) {
    const c = document.createElement("canvas");
    c.width = 320;
    c.height = 224;
    const ctx = c.getContext("2d");
    if (type === "road") {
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
  return {geometric, label, sample};
})();
