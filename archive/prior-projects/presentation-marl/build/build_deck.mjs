import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = "/media/code/presentation-marl";
const buildDir = path.join(workspaceDir, "presentation/.build");
const assetsDir = path.join(buildDir, "assets");
const outputDir = path.join(workspaceDir, "presentation/output");
const finalPath = path.join(outputDir, "ارائه-پروژه-کارشناسی-MARL.pptx");
const skillDir = "/home/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations";
const pythonExe = "/home/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3";
process.env.RUNTIME_NODE_MODULES = "/home/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules";
const FONT = "Noto Sans Arabic";
const W = 1280;
const H = 720;
const C = {
  bg: "#F7F8F4", ink: "#162B3A", muted: "#657783", teal: "#0C817B",
  teal2: "#BFE5DF", blue: "#286A8B", amber: "#E8A23B", red: "#B9574F",
  pale: "#EAF2F1", white: "#FFFFFF", line: "#D8E2E0", dark: "#102A35",
};

await fs.mkdir(buildDir, { recursive: true });
await fs.mkdir(outputDir, { recursive: true });

const p = Presentation.create({ slideSize: { width: W, height: H } });

function rect(slide, left, top, width, height, fill, radius = 0, line = "none") {
  return slide.shapes.add({
    geometry: radius ? "roundRect" : "rect",
    position: { left, top, width, height },
    fill,
    line: line === "none" ? { fill: "none", width: 0 } : { fill: line, width: 1 },
  });
}

function text(slide, value, left, top, width, height, opts = {}) {
  const s = slide.shapes.add({
    geometry: "textbox", position: { left, top, width, height },
    fill: "none", line: { fill: "none", width: 0 },
  });
  s.text = value;
  s.text.style = {
    typeface: opts.font ?? FONT,
    fontSize: opts.size ?? 26,
    bold: opts.bold ?? false,
    color: opts.color ?? C.ink,
    alignment: opts.align ?? "right",
    verticalAlignment: opts.valign ?? "middle",
    autoFit: opts.autoFit ?? "shrinkText",
    lineSpacing: opts.lineSpacing ?? 1.05,
    insets: opts.insets ?? { top: 2, right: 4, bottom: 2, left: 4 },
  };
  return s;
}

function base(slide, titleValue, n, section = "") {
  slide.background.fill = C.bg;
  rect(slide, 0, 0, W, 12, C.teal);
  text(slide, titleValue, 430, 34, 770, 64, { size: 34, bold: true });
  rect(slide, 1188, 42, 12, 48, C.amber, 4);
  if (section) text(slide, section, 72, 45, 280, 34, { size: 15, color: C.muted, align: "left" });
  rect(slide, 72, 674, 1136, 1, C.line);
  text(slide, String(n).padStart(2, "0"), 72, 680, 50, 24, { size: 13, color: C.muted, align: "left" });
  text(slide, "پروژه کارشناسی هوش مصنوعی", 910, 680, 298, 24, { size: 13, color: C.muted });
}

function note(slide, value) {
  slide.speakerNotes.textFrame.setText(value);
}

function list(slide, items, left, top, width, rowH = 62, opts = {}) {
  items.forEach((item, i) => {
    const y = top + i * rowH;
    rect(slide, left + width - 12, y + 18, 9, 9, opts.marker ?? C.teal, 2);
    text(slide, item, left, y, width - 28, rowH - 5, {
      size: opts.size ?? 23, color: opts.color ?? C.ink,
      bold: opts.bold ?? false, valign: "middle",
    });
  });
}

async function image(slide, file, left, top, width, height, alt, fit = "contain", radius = 0) {
  const bytes = new Uint8Array(await fs.readFile(file));
  const ext = path.extname(file).toLowerCase();
  slide.images.add({
    blob: bytes,
    contentType: ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : "image/png",
    alt, fit, geometry: radius ? "roundRect" : "rect",
    ...(radius ? { borderRadius: radius } : {}),
    position: { left, top, width, height },
  });
}

function label(slide, value, left, top, width, color = C.teal) {
  text(slide, value, left, top, width, 34, { size: 16, bold: true, color, align: "center" });
}

// 1 — Cover
{
  const s = p.slides.add();
  s.background.fill = C.dark;
  rect(s, 0, 0, 20, H, C.teal);
  rect(s, 940, 0, 340, H, "#143B48");
  await image(s, path.join(assetsDir, "uni_logo.png"), 1010, 70, 190, 190, "نشان دانشگاه اصفهان");
  text(s, "دانشگاه اصفهان", 875, 286, 340, 40, { size: 22, color: C.teal2, bold: true });
  text(s, "دانشکده مهندسی کامپیوتر", 875, 326, 340, 36, { size: 18, color: C.white });
  text(s, "گروه مهندسی هوش مصنوعی", 875, 362, 340, 36, { size: 18, color: C.white });
  text(s, "پروژه کارشناسی", 875, 444, 340, 36, { size: 18, color: C.amber, bold: true });
  text(s, "شبیه‌سازی و بهینه‌سازی جایابی\nایستگاه‌های پایه‌ی چندسطحی\nبا یادگیری تقویتی", 82, 120, 790, 230, { size: 46, bold: true, color: C.white, lineSpacing: 1.1 });
  rect(s, 82, 375, 620, 3, C.teal);
  text(s, "Multi-level Base Stations Positioning Simulation and Optimization using Reinforcement Learning", 82, 398, 740, 88, { size: 22, color: C.teal2, align: "left" });
  text(s, "دانشجو: ....", 500, 570, 330, 38, { size: 19, color: C.white });
  text(s, "استاد راهنما: ....", 82, 570, 330, 38, { size: 19, color: C.white, align: "left" });
  text(s, "سال تحصیلی ۱۴۰۴–۱۴۰۵", 82, 646, 300, 26, { size: 15, color: C.muted, align: "left" });
  note(s, "عنوان و مشخصات مطابق صفحه عنوان گزارش. نام دانشجو و استاد راهنما در گزارش با جای‌خالی ثبت شده‌اند.");
}

// 2 — Motivation
{
  const s = p.slides.add(); base(s, "انگیزه و بیان مسئله", 2, "مقدمه و کلیات");
  await image(s, path.join(workspaceDir, "report/figures/VBS.jpg"), 72, 130, 460, 455, "نمونه واقعی ایستگاه پایه خودرویی", "cover", 16);
  text(s, "تقاضای ارتباطی ناگهانی", 600, 138, 560, 48, { size: 29, bold: true, color: C.teal });
  list(s, ["بحران‌ها و رویدادهای پرتراکم", "نواحی فاقد زیرساخت ثابت", "استقرار سریع ایستگاه‌های متحرک", "پوشش یکتای کاربران"], 620, 208, 540, 72, { size: 24 });
  rect(s, 620, 520, 540, 2, C.line);
  text(s, "هدف اصلی", 1000, 536, 160, 34, { size: 17, bold: true, color: C.amber });
  text(s, "جایابی هماهنگ VBS و FBS", 620, 566, 540, 46, { size: 26, bold: true });
  note(s, "منبع: فصل اول گزارش، بخش بیان مسئله و اهمیت موضوع. تصویر VBS از شکل گزارش.");
}

// 3 — RL basics
{
  const s = p.slides.add(); base(s, "مفاهیم پایه یادگیری تقویتی", 3, "مبانی نظری");
  const nodes = [
    ["عامل", "تصمیم‌گیرنده", 970, 185, C.teal], ["محیط", "نقشه و کاربران", 160, 185, C.blue],
    ["کنش", "انتخاب موقعیت", 765, 410, C.amber], ["پاداش", "کیفیت پوشش", 360, 410, C.red],
  ];
  for (const [a,b,x,y,c] of nodes) {
    rect(s, x, y, 190, 108, C.white, 16, C.line);
    rect(s, x, y, 190, 7, c, 4);
    text(s, a, x+14, y+16, 162, 38, { size: 26, bold: true, color: c, align: "center" });
    text(s, b, x+14, y+56, 162, 32, { size: 17, color: C.muted, align: "center" });
  }
  text(s, "سیاست  π(a|o)", 515, 270, 250, 54, { size: 30, bold: true, align: "center" });
  text(s, "نگاشت مشاهده به احتمال کنش", 470, 324, 340, 38, { size: 18, color: C.muted, align: "center" });
  rect(s, 255, 347, 710, 2, C.line);
  text(s, "تجربه، بازخورد، بهبود سیاست", 440, 560, 400, 45, { size: 26, bold: true, color: C.teal, align: "center" });
  note(s, "منبع: فصل دوم گزارش، مبانی یادگیری تقویتی و فرایند تصمیم‌گیری مارکوف.");
}

// 4 — MDP
{
  const s = p.slides.add(); base(s, "فرایند تصمیم‌گیری مارکوف", 4, "مبانی نظری");
  text(s, "MDP", 72, 138, 260, 80, { size: 54, bold: true, color: C.teal, align: "left" });
  text(s, "⟨ S , A , P , R , γ ⟩", 72, 218, 470, 70, { size: 38, bold: true, color: C.dark, align: "left" });
  const rows = [["S", "حالت"], ["A", "کنش"], ["P", "گذار"], ["R", "پاداش"], ["γ", "تنزیل آینده"]];
  rows.forEach((r,i)=>{
    const y=142+i*86;
    text(s,r[0],920,y,100,48,{size:30,bold:true,color:C.teal,align:"center"});
    rect(s,900,y+55,210,1,C.line);
    text(s,r[1],610,y,280,48,{size:25,bold:true});
  });
  rect(s, 72, 336, 470, 170, C.pale, 18);
  text(s, "Gₜ = rₜ + γrₜ₊₁ + γ²rₜ₊₂ + …", 92, 356, 430, 56, { size: 29, bold: true, align: "center" });
  text(s, "V(s) = E[G | s]", 92, 420, 430, 48, { size: 27, color: C.blue, bold: true, align: "center" });
  text(s, "حالت کامل ≠ مشاهده محلی", 72, 548, 470, 50, { size: 25, bold: true, color: C.red, align: "center" });
  note(s, "منبع: فصل دوم گزارش. تمایز حالت کامل و مشاهده محلی برای این پروژه اساسی است.");
}

// 5 — MARL
{
  const s = p.slides.add(); base(s, "یادگیری تقویتی چندعامله", 5, "مبانی نظری");
  text(s, "MARL", 72, 142, 250, 72, { size: 52, bold: true, color: C.teal, align: "left" });
  text(s, "چند سیاست، یک محیط مشترک", 72, 210, 420, 45, { size: 24, color: C.muted, align: "left" });
  const ys=[150,254,358,462];
  const items=[["همکاری", "هدف مشترک پوشش"], ["ناایستایی", "تغییر هم‌زمان سیاست‌ها"], ["اعتباردهی", "سهم هر عامل"], ["ناهمگنی", "کنش و قید فیزیکی متفاوت"]];
  items.forEach((it,i)=>{
    text(s,it[0],930,ys[i],220,44,{size:27,bold:true,color:i===1?C.red:C.teal});
    text(s,it[1],560,ys[i],350,44,{size:21,color:C.ink});
    rect(s,560,ys[i]+58,590,1,C.line);
  });
  rect(s,72,328,420,180,C.white,18,C.line);
  text(s,"POSG",92,345,380,45,{size:31,bold:true,color:C.blue,align:"center"});
  text(s,"مشاهده جزئی\nکنش مشترک\nگذار وابسته به همه عامل‌ها",92,397,380,92,{size:21,align:"center"});
  note(s, "منبع: فصل دوم گزارش، یادگیری تقویتی چندعامله و بازی تصادفی با مشاهده‌پذیری جزئی.");
}

// 6 — Challenges
{
  const s = p.slides.add(); base(s, "چالش‌های بنیادین سیستم", 6, "مبانی نظری");
  list(s, ["مشاهده‌پذیری جزئی", "ناایستایی ناشی از یادگیری هم‌زمان", "مسئله اعتباردهی", "تقارن عامل‌های هم‌نوع"], 690, 145, 470, 92, { size: 25, marker: C.red });
  list(s, ["قید حرکت VBS روی گراف", "وابستگی FBS به خودروی میزبان", "هم‌پوشانی نواحی خدمت", "تغییر توزیع کاربران"], 120, 145, 470, 92, { size: 25, marker: C.amber });
  text(s, "چالش‌های MARL", 770, 535, 360, 44, { size: 25, bold: true, color: C.red, align: "center" });
  text(s, "چالش‌های محیط", 180, 535, 360, 44, { size: 25, bold: true, color: C.amber, align: "center" });
  note(s, "منبع: فصل‌های اول و دوم گزارش. تمرکز ارائه بر چالش‌های استاندارد MARL است.");
}

// 7 — CTDE
{
  const s = p.slides.add(); base(s, "آموزش متمرکز و اجرای غیرمتمرکز", 7, "مبانی نظری");
  rect(s, 645, 136, 515, 210, C.pale, 20);
  text(s, "آموزش", 945, 156, 180, 42, { size: 30, bold: true, color: C.teal });
  text(s, "Critic مرکزی", 680, 210, 430, 44, { size: 28, bold: true, align: "center" });
  text(s, "حالت مشترک و اطلاعات همه عامل‌ها", 680, 264, 430, 36, { size: 20, color: C.muted, align: "center" });
  rect(s, 120, 136, 435, 420, C.white, 20, C.line);
  text(s, "اجرا", 335, 156, 180, 42, { size: 30, bold: true, color: C.blue });
  ["Actor نوع VBS", "Actor نوع FBS"].forEach((v,i)=>{
    rect(s,170,230+i*130,335,86,i?"#EEF3F8":"#E7F4F1",14);
    text(s,v,185,242+i*130,305,34,{size:25,bold:true,color:i?C.blue:C.teal,align:"center"});
    text(s,"مشاهده محلی",185,280+i*130,305,26,{size:17,color:C.muted,align:"center"});
  });
  text(s, "CTDE", 720, 405, 390, 66, { size: 48, bold: true, color: C.teal, align: "center" });
  text(s, "هماهنگی در آموزش\nاستقلال در اجرا", 720, 476, 390, 82, { size: 25, bold: true, align: "center" });
  note(s, "منبع: فصل دوم گزارش، آموزش متمرکز و اجرای غیرمتمرکز. Critic فقط در آموزش از اطلاعات سراسری استفاده می‌کند.");
}

// 8 — Actor critic
{
  const s = p.slides.add(); base(s, "ساختار بازیگر و منتقد", 8, "مبانی نظری");
  rect(s, 700, 140, 460, 390, C.white, 20, C.line);
  text(s,"Actor",930,165,190,48,{size:34,bold:true,color:C.teal});
  list(s,["ورودی: مشاهده محلی", "خروجی: توزیع احتمال کنش", "هدف: انتخاب کنش بهتر"],740,230,380,78,{size:23});
  rect(s, 120, 140, 460, 390, C.pale, 20);
  text(s,"Critic",350,165,190,48,{size:34,bold:true,color:C.blue});
  list(s,["ورودی: حالت آموزشی", "خروجی: ارزش مورد انتظار", "هدف: کاهش واریانس یادگیری"],160,230,380,78,{size:23,marker:C.blue});
  rect(s, 300, 560, 680, 2, C.line);
  text(s,"A = G − V(s)",440,575,400,52,{size:34,bold:true,color:C.dark,align:"center"});
  note(s, "منبع: فصل دوم گزارش، ساختار Actor–Critic. جزئیات منتقد سه‌سر عمداً در ارائه کم‌رنگ شده است.");
}

// 9 — PPO
{
  const s = p.slides.add(); base(s, "الگوریتم PPO و تخمین GAE", 9, "مبانی نظری");
  text(s,"PPO",72,130,250,70,{size:52,bold:true,color:C.teal,align:"left"});
  text(s,"به‌روزرسانی کنترل‌شده سیاست",72,200,440,42,{size:23,color:C.muted,align:"left"});
  rect(s,72,284,480,180,C.white,18,C.line);
  text(s,"L = min(qA, clip(q, 1−ε, 1+ε)A)",92,320,440,62,{size:25,bold:true,align:"center"});
  text(s,"جلوگیری از تغییر ناگهانی سیاست",92,392,440,38,{size:19,color:C.muted,align:"center"});
  const steps=[["۱","جمع‌آوری تجربه"],["۲","محاسبه بازگشت و مزیت"],["۳","به‌روزرسانی Actor و Critic"],["۴","تکرار با سیاست تازه"]];
  steps.forEach((st,i)=>{
    const y=136+i*112;
    rect(s,650,y,70,70,i===0?C.teal:C.dark,35);
    text(s,st[0],650,y,70,70,{size:27,bold:true,color:C.white,align:"center"});
    text(s,st[1],745,y+5,410,60,{size:24,bold:true});
  });
  text(s,"γ = 0.99     λ = 0.95     ε = 0.20",72,535,480,44,{size:24,bold:true,color:C.blue,align:"center"});
  note(s, "منبع: فصل دوم و جدول هایپرپارامترهای فصل چهارم گزارش. GAE تعادل سوگیری و واریانس را کنترل می‌کند.");
}

// 10 — System model
{
  const s = p.slides.add(); base(s, "معماری سیستم و مدل پوشش", 10, "مدل‌سازی سیستم");
  await image(s, path.join(workspaceDir,"report/figures/FBS.png"), 72, 132, 300, 400, "نمونه ایستگاه پایه پرنده", "contain", 12);
  text(s,"VBS",1010,140,150,50,{size:34,bold:true,color:C.teal});
  list(s,["حرکت روی گراف جاده", "شعاع پوشش ۱۲ واحد", "ظرفیت ۵۰ کاربر"],690,195,470,60,{size:21});
  text(s,"FBS",1010,390,150,50,{size:34,bold:true,color:C.blue});
  list(s,["موقعیت نسبی به میزبان", "شعاع پوشش ۲۵ واحد", "مهار بیشینه ۳۰ واحد"],690,445,470,60,{size:21,marker:C.blue});
  rect(s,420,160,200,320,C.pale,18);
  text(s,"پوشش یکتا",440,190,160,45,{size:27,bold:true,color:C.teal,align:"center"});
  text(s,"|U₁ ∪ U₂ ∪ … ∪ Uₙ|\n────────────\n|U|",440,262,160,130,{size:25,bold:true,align:"center"});
  text(s,"هر کاربر فقط یک‌بار",440,410,160,38,{size:17,color:C.muted,align:"center"});
  note(s,"منبع: فصل‌های اول تا سوم گزارش. مدل، لایه کنترل موقعیت‌یابی است و ادعای شبیه‌سازی کامل کانال رادیویی ندارد.");
}

// 11 — Environment
{
  const s = p.slides.add(); base(s, "ساختار گراف و محیط سناریو", 11, "مدل‌سازی سیستم");
  await image(s,path.join(workspaceDir,"report/figures/pygame.png"),72,125,810,515,"نمای شبیه‌ساز چندعامله","contain",12);
  list(s,["گراف Y شکل نامتقارن", "۱۰۰۰ کاربر", "تصمیم هم‌زمان عامل‌ها", "رابط موازی PettingZoo"],920,160,270,82,{size:21});
  text(s,"پوشش نمونه: ۸۸٫۶٪",920,520,270,42,{size:22,bold:true,color:C.teal});
  text(s,"هم‌پوشانی: ۶٫۷٪",920,562,270,36,{size:19,color:C.muted});
  note(s,"منبع: شکل داشبورد استنتاج در فصل چهارم؛ مدل عمومی seed 242 روی seed آزمون 10000، گام 4.");
}

// 12 — O/A/R
{
  const s = p.slides.add(); base(s, "مشاهده، کنش و پاداش", 12, "طراحی محیط");
  const cols=[
    ["مشاهده",C.teal,["موقعیت و پوشش محلی","حسگر جهت‌دار ۸ بخشی","شناسه عامل"]],
    ["کنش",C.blue,["VBS: شاخه و اسلات مطلق","FBS: ماندن یا ۱۶ حرکت","فضاهای نوع‌ویژه"]],
    ["پاداش",C.amber,["پوشش تیمی","سهم حاشیه‌ای","جریمه هم‌پوشانی"]],
  ];
  cols.forEach((c,i)=>{
    const x=70+(2-i)*390;
    text(s,c[0],x,138,340,52,{size:31,bold:true,color:c[1],align:"center"});
    rect(s,x,198,340,3,c[1]);
    list(s,c[2],x+10,230,320,88,{size:21,marker:c[1]});
  });
  rect(s,180,535,920,76,C.dark,16);
  text(s,"Rᵢ = 0.25 mᵢ + 0.50 C − 0.20 oᵢ",230,546,820,54,{size:29,bold:true,color:C.white,align:"center"});
  note(s,"منبع: فصل سوم گزارش. پاداش سرعت فقط هنگام موفقیت افزوده می‌شود و معنای مقیاس پاداش در طول آموزش ثابت است.");
}

// 13 — Parameters table
{
  const s = p.slides.add(); base(s, "تنظیمات شبیه‌سازی و هایپرپارامترها", 13, "نتایج تجربی");
  const values=[
    ["پارامتر","مقدار"], ["کاربر / افق اپیزود","۱۰۰۰ / ۱۰۰ گام"],
    ["اپیزود مجاز","۲۰۰۰"], ["نرخ یادگیری","3×10⁻⁴"],
    ["دور PPO / اندازه دسته","۴ / ۶۴"], ["ضریب کلیپ / آنتروپی","۰٫۲۰ / ۰٫۰۱"],
    ["γ / λ در GAE","۰٫۹۹ / ۰٫۹۵"], ["آزمون نهایی","۱۰۰ seed ندیده"],
  ];
  const table=s.tables.add({rows:values.length,columns:2,left:220,top:130,width:840,height:490,columnWidths:[420,420],values});
  table.borders.assign({style:"solid",fill:C.line,width:1});
  table.cells.block({row:0,column:0,rowCount:1,columnCount:2}).assign({fill:C.dark,textStyle:{typeface:FONT,fontSize:21,bold:true,color:C.white,alignment:"center"},anchor:"middle"});
  table.cells.block({row:1,column:0,rowCount:values.length-1,columnCount:2}).assign({textStyle:{typeface:FONT,fontSize:19,color:C.ink,alignment:"center"},anchor:"middle"});
  for(let i=1;i<values.length;i++) if(i%2===0) table.cells.block({row:i,column:0,rowCount:1,columnCount:2}).fill=C.pale;
  note(s,"منبع: جدول‌های پروتکل stable-final و هایپرپارامترهای نهایی PPO در فصل چهارم گزارش.");
}

// 14 — Training
{
  const s = p.slides.add(); base(s, "تحلیل روند یادگیری و همگرایی", 14, "نتایج تجربی");
  await image(s,path.join(assetsDir,"ch4_training_reward.png"),72,132,830,430,"روند پاداش آموزش عمومی","contain",8);
  text(s,"رشد پاداش",930,160,250,44,{size:27,bold:true,color:C.teal});
  text(s,"حدود ۱۰۰ تا بیش از ۳۰۰",930,208,250,58,{size:21,color:C.ink});
  text(s,"انتخاب مدل",930,320,250,44,{size:27,bold:true,color:C.blue});
  text(s,"بهترین پوشش اعتبارسنجی",930,368,250,58,{size:21,color:C.ink});
  text(s,"هشدار",930,480,250,44,{size:27,bold:true,color:C.red});
  text(s,"طول اپیزود در هدف ۹۹٪ ثابت ماند",930,528,250,70,{size:19,color:C.ink});
  note(s,"منبع: شکل روند پاداش آموزش عمومی و تحلیل همگرایی فصل چهارم. نوار، بازه اطمینان تقریبی 95 درصد سه اجراست.");
}

// 15 — Generalization
{
  const s = p.slides.add(); base(s, "ارزیابی تعمیم‌پذیری", 15, "نتایج تجربی");
  await image(s,path.join(assetsDir,"ch4_generalization.png"),72,130,760,430,"توزیع پوشش مدل ثابت و عمومی","contain",8);
  text(s,"۸۷٫۲۸۳٪",900,155,250,62,{size:40,bold:true,color:C.red,align:"center"});
  label(s,"مدل ثابت",900,220,250,C.red);
  text(s,"۸۹٫۰۴۲٪",900,315,250,62,{size:40,bold:true,color:C.teal,align:"center"});
  label(s,"میانگین سه مدل عمومی",875,380,300,C.teal);
  rect(s,880,450,290,2,C.line);
  text(s,"بهبود ۱٫۷۶ واحد درصد",875,474,300,52,{size:23,bold:true,color:C.blue,align:"center"});
  text(s,"۳۰۰ ارزیابی عمومی",875,535,300,36,{size:18,color:C.muted,align:"center"});
  note(s,"منبع: جدول و شکل تعمیم‌پذیری فصل چهارم. هر مدل روی 100 seed ندیده ارزیابی شده است.");
}

// 16 — Scalability
{
  const s = p.slides.add(); base(s, "ارزیابی کارایی مقیاس‌پذیری پوشش", 16, "نتایج تجربی");
  await image(s,path.join(assetsDir,"ch4_scalability.png"),72,132,770,440,"اثر تعداد زوج‌های VBS و FBS بر پوشش","contain",8);
  const stats=[["۶ زوج","۹۲٫۷۰۶٪","میانگین بالاتر از ۹۰٪",C.blue],["۷ زوج","۹۷٫۶۶۰٪","عبور ۱۰۰٪ از آستانه ۹۵٪",C.teal],["تا ۷ زوج","۰٪","عبور از آستانه ۹۹٪",C.red]];
  stats.forEach((st,i)=>{
    const y=135+i*145;
    text(s,st[0],1040,y,140,34,{size:19,bold:true,color:st[3]});
    text(s,st[1],870,y+34,310,55,{size:34,bold:true,color:st[3],align:"center"});
    text(s,st[2],860,y+88,320,32,{size:17,color:C.muted,align:"center"});
  });
  text(s,"حداقل تعداد به معیار تضمین وابسته است",850,590,340,45,{size:20,bold:true,color:C.dark,align:"center"});
  note(s,"منبع: جدول و شکل مقیاس‌پذیری فصل چهارم. برای میانگین 90 درصد شش زوج کافی است؛ برای موفقیت در دست‌کم 90 درصد سناریوها، هفت زوج لازم است.");
}

// 17 — Conclusion
{
  const s = p.slides.add(); base(s, "جمع‌بندی و مسیر آینده", 17, "نتیجه‌گیری");
  text(s,"جمع‌بندی",1010,135,160,42,{size:29,bold:true,color:C.teal});
  list(s,["محیط موازی MARL برای عامل‌های ناهمگن", "یادگیری PPO در چارچوب CTDE", "پوشش میانگین ۹۷٫۶۶٪ با هفت زوج", "تصمیم ده عامل در ۵٫۲۰ میلی‌ثانیه"],650,190,520,70,{size:21});
  rect(s,610,140,2,440,C.line);
  text(s,"مسیر آینده",390,135,160,42,{size:29,bold:true,color:C.blue});
  list(s,["آموزش هشت و نه زوج", "نقشه‌های شهری واقعی", "مدل کانال و تداخل دقیق‌تر", "انرژی، ایمنی و تحرک کاربران"],90,190,470,70,{size:21,marker:C.blue});
  text(s,"هدف ۹۹٪ در دامنه فعلی حاصل نشد",90,520,470,52,{size:23,bold:true,color:C.red,align:"center"});
  note(s,"منبع: فصل پنجم گزارش و جمع‌بندی فصل چهارم. 67 آزمون خودکار با موفقیت اجرا شده‌اند.");
}

// 18 — Q&A
{
  const s = p.slides.add();
  s.background.fill=C.dark;
  rect(s,0,0,W,12,C.teal);
  await image(s,path.join(assetsDir,"uni_logo.png"),545,85,190,190,"نشان دانشگاه اصفهان");
  text(s,"پرسش و پاسخ",260,310,760,90,{size:54,bold:true,color:C.white,align:"center"});
  text(s,"سپاس از توجه شما",360,415,560,48,{size:27,color:C.teal2,align:"center"});
  rect(s,500,500,280,3,C.amber);
  note(s,"پایان ارائه.");
}

const stagingDir = path.join(workspaceDir, ".codex-finalizer");
await fs.mkdir(stagingDir, { recursive: true });
const candidatePath = path.join(stagingDir, "candidate-marl-fa.pptx");
await (await PresentationFile.exportPptx(p)).save(candidatePath);

const { finalizePresentation } = await import(pathToFileURL(path.join(skillDir,"container_tools/artifact_tool_utils.mjs")).href);
const result = await finalizePresentation({
  explicitTotalSlideCount: 18,
  requiredNativeTableOwnerSlides: [13],
  requiredNativeChartOwnerSlides: [],
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: pythonExe,
  integrityValidatorPath: path.join(skillDir,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry","--validate-heading-fit","--require-native-table-slide","13"],
  fontPolicy: { basis: "design", families: [FONT] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir,"marl-fa.validation.json"),
});

console.log(JSON.stringify({finalPath,result},null,2));
