"use strict";

// 按编号查找盲评页面元素。
const byId = id => document.getElementById(id);
const labels = {tile:"直接平铺", mirror:"镜像扩充", ai:"AI 纹理"};
const scores = {mae:"像素误差", color:"颜色分布差", gradient:"梯度误差", seam:"接缝差", repeat:"重复率差"};
const dimensions = {natural:"纹理自然度", seamless:"接缝隐蔽度"};
let groups = [], index = 0, revealed = false, completed = false;
const session = Array.from(crypto.getRandomValues(new Uint32Array(3)), n => n.toString(16).padStart(8,"0")).join("");

// 原地随机打乱数组，减少样本次序对评分的影响。
function shuffle(values) {
  for (let i = values.length-1; i > 0; --i) {
    const j = Math.floor(Math.random()*(i+1));
    [values[i],values[j]] = [values[j],values[i]];
  }
  return values;
}

// 创建带可选文本的子元素并返回它，便于继续添加内容。
function add(parent, tag, text) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  parent.append(node);
  return node;
}

// 统计所有方案和评分维度均已填写的样本组数。
function progress() {
  byId("progress").value = groups.filter(g => g.cards.every(card =>
    Object.keys(dimensions).every(key => card[key]))).length;
}

// 为每张匿名卡片生成自然度和接缝隐蔽度的五级评分控件。
function ratings(article, card, letter) {
  for (const [key,title] of Object.entries(dimensions)) {
    const field = add(article,"fieldset");
    add(field,"legend",title);
    field.setAttribute("aria-label",letter+" "+title);
    for (let n=1; n<=5; n++) {
      const label = add(field,"label");
      const control = add(label,"input");
      control.type = "radio";
      control.name = key+letter;
      control.required = true;
      control.value = n;
      control.checked = card[key] === n;
      control.onchange = () => { card[key] = n; progress(); };
      add(label,"span",n);
    }
  }
}

// 渲染当前样本，根据是否揭晓决定显示匿名评分或真实方法及误差。
function render() {
  const group = groups[index], last = index === groups.length-1;
  byId("counter").textContent = "样本 "+(index+1)+" / "+groups.length;
  byId("prev").disabled = index===0;
  byId("next").textContent = last ? "完成评分并揭晓" : "下一组";
  byId("next").hidden = revealed && last;
  byId("next").disabled = true;
  byId("save").hidden = !completed;
  byId("progress").hidden = revealed;
  byId("inspect").hidden = revealed || groups.some(g => g.cards.some(c => c.natural || c.seamless));
  byId("message").textContent = "";
  byId("samples").replaceChildren();
  const pending = [];
  // 将样本图片的解码任务加入等待列表，防止未加载完成时翻页。
  function load(img, key) {
    img.src = "/static/holdout/"+group.name+"_"+key+".png";
    pending.push(img.decode());
  }
  group.cards.forEach((card, i) => {
    const letter = "ABC"[i], method = card.method;
    const article = add(byId("samples"),"article");
    const title = "方案 "+letter+(revealed ? " · "+labels[method] : "");
    add(article,"h2",title);
    const img = add(add(article,"figure"),"img");
    img.alt = title+"的扩充地图";
    img.width = 320;
    img.height = 224;
    load(img,method);
    if (!revealed) return ratings(article,card,letter);
    const list = add(article,"dl");
    for (const [key,label] of Object.entries(scores)) {
      add(list,"dt",label);
      add(list,"dd",group.scores[method][key].toFixed(2));
    }
    if (completed) {
      add(list,"dt","你的自然度 / 隐蔽度");
      add(list,"dd",card.natural+" / "+card.seamless);
    }
  });
  byId("reference").hidden = !revealed;
  if (revealed) {
    byId("title").textContent = "三种方法的外围误差";
    byId("guide").textContent = "对照下方原图检查接缝和重复图案。这里展示一次固定输出，所有样本都使用相同的种子。";
    byId("hint").textContent = completed ? "评分已完成。请在关闭页面前导出 CSV。" : "当前为只读演示，没有记录评分。";
    byId("sampleName").textContent = "ambientCG · "+group.name;
    load(byId("reference").querySelector("img"),"truth");
  }
  const current = ++render.version;
  Promise.all(pending).then(() => {
    if (current===render.version) byId("next").disabled = false;
  }).catch(() => {
    if (current===render.version) byId("message").textContent = "图片载入失败，请检查演示包里的 web/holdout 目录。";
  });
}
render.version = 0;

// 切换样本编号并重新渲染对应页面。
function changePage(i) {
  index = i;
  render();
  byId("counter").scrollIntoView({block:"start"});
}

byId("survey").onchange = () => { byId("inspect").hidden = true; };
// 验证当前组评分，转到下一组或结束盲评并揭晓方法。
byId("survey").onsubmit = event => {
  event.preventDefault();
  if (byId("next").disabled) return;
  if (index < groups.length-1) return changePage(index+1);
  if (revealed || byId("progress").value!==groups.length) return;
  completed = revealed = true;
  changePage(0);
};
byId("prev").onclick = () => changePage(index-1);
byId("outline").onchange = event => byId("samples").classList.toggle("outlined",event.target.checked);
byId("inspect").onclick = () => { revealed=true; changePage(0); };
// 导出本次匿名评分记录，供离线统计。
byId("save").onclick = () => {
  if (!completed) return;
  const lines = ["session,sample,position,method,natural,seamless"];
  for (const g of groups) g.cards.forEach((c,i) =>
    lines.push([session,g.name,"ABC"[i],c.method,c.natural,c.seamless].join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
  a.download = "TextureTiles-"+session+".csv";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href),1000);
};

fetch("/static/holdout/index.json").then(response => response.json()).then(data => {
  groups = data.samples.map(g => ({...g, cards:shuffle(Object.keys(labels)).map(method => ({method}))}));
  byId("progress").max = groups.length;
  byId("inspect").disabled = false;
  render();
}).catch(() => { byId("message").textContent = "无法读取测试样本，请从本机演示服务打开页面。"; });
