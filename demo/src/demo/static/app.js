"use strict";
const $ = s => document.querySelector(s);
/** el("div.card", {onclick}, child...): text always goes through textContent. */
function el(spec, props = {}, ...kids) {
  const [tag, ...classes] = spec.split("."), node = document.createElement(tag);
  if (classes.length) node.className = classes.join(" ");
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat().filter(k => k !== null && k !== undefined && k !== false));
  return node;
}
function svg(tag, attrs = {}, ...kids) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...kids);
  return node;
}
const num = n => n.toLocaleString("de-DE");

/* ---------- topics: name, dark and light colour, 24x24 line icon ---------- */
const PAPER = "M4 5h13v14H6a2 2 0 0 1-2-2zM17 9h3v8a2 2 0 0 1-3 2M7 9h7M7 12.5h7M7 16h4";
const TOPIC = {
  news: ["Thời sự", "#1f5fb5", "#5b9be8", PAPER],
  sports: ["Thể thao", "#1d7a3f", "#4fb574", "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M12 8l4 3-1.5 4.5h-5L8 11zM12 8V3.2M16 11l4.6-1.6M14.5 15.5l2.8 4M9.5 15.5l-2.8 4M8 11 3.4 9.4"],
  finance: ["Tài chính", "#0d6f78", "#37aeb0", "M4 20h16M6 16v-4M10.5 16V9M15 16v-6M19 16V5"],
  foodanddrink: ["Ẩm thực", "#b4530a", "#f0a044", "M7 3v18M4.5 3v5a2.5 2.5 0 0 0 5 0V3M17 21v-7M17 14c-2 0-3-2-3-5s1.5-6 3-6z"],
  travel: ["Du lịch", "#0a6c9e", "#52bde2", "M3 13l18-8-6 15-3.5-6zM11.5 14 21 5"],
  lifestyle: ["Đời sống", "#b3264f", "#ef7c9c", "M12 20S4 15.2 4 9.5A4.2 4.2 0 0 1 12 7.6 4.2 4.2 0 0 1 20 9.5C20 15.2 12 20 12 20z"],
  video: ["Video", "#4f3aa8", "#9682ea", "M4 5h16v14H4zM10 9l5 3-5 3z"],
  weather: ["Thời tiết", "#38658f", "#8fc0e6", "M7 18h10a4 4 0 0 0 .5-8A5.5 5.5 0 0 0 7 9.2 4.4 4.4 0 0 0 7 18z"],
  health: ["Sức khỏe", "#0f7a58", "#55c69a", "M9 4h6v5h5v6h-5v5H9v-5H4V9h5z"],
  autos: ["Ô tô", "#3d495f", "#8b99b5", "M4 16v-4l2-5h12l2 5v4zM4 12h16M7 16v2.5M17 16v2.5M7.5 14h.1M16.5 14h.1"],
  tv: ["Truyền hình", "#74349a", "#bd7edb", "M4 8h16v11H4zM8 3l4 5 4-5"],
  music: ["Âm nhạc", "#a0286f", "#e377bb", "M9 18V6l10-2v12M9 18a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M19 16a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0"],
  entertainment: ["Giải trí", "#b5362c", "#f28a70", "M12 3.5l2.6 5.4 5.9.8-4.3 4.1 1 5.9-5.2-2.8-5.2 2.8 1-5.9L3.5 9.7l5.9-.8z"],
  movies: ["Phim ảnh", "#85590f", "#d6a647", "M4 10h16v10H4zM4 10l1-5 15-1v3L4 10M9 9.3l1-4.7M14 8.3l1-4"],
  kids: ["Trẻ em", "#a8481f", "#f0a06b", "M12 3a6 6 0 0 1 6 6c0 4-3 7-6 7s-6-3-6-7a6 6 0 0 1 6-6M12 16l-1.5 2h3zM12 18v3"],
  games: ["Trò chơi", "#4a4f8c", "#9095d8", "M7 8h10a4 4 0 0 1 4 5l-1 4-4-3H8l-4 3-1-4a4 4 0 0 1 4-5M8 10v3M6.5 11.5h3M15.5 11h.1M17.5 12.5h.1"],
  middleeast: ["Trung Đông", "#6b5a3c", "#bba67c", "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"],
  northamerica: ["Bắc Mỹ", "#4c5f58", "#93ada3", "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"],
};
const look = t => TOPIC[t] || [t, "#4c5566", "#98a2b5", PAPER];
const name = t => look(t)[0], tint = t => `--a:${look(t)[1]}`;
const strokes = (t, width = 1.6, extra = {}) => svg("path", {d: look(t)[3], fill: "none", stroke: "#fff", "stroke-width": width, "stroke-linejoin": "round", "stroke-linecap": "round", ...extra});
const icon = t => svg("svg", {viewBox: "0 0 24 24", "aria-hidden": "true"}, strokes(t, 1.8));
/** MIND has no photos: each article gets a drawing in its topic's colours, varied by its number. */
let drawn = 0;
function art(t, seed = 0, square = false) {
  const id = "g" + drawn++, W = square ? 200 : 600, H = 200, r = k => ((seed * 7919 + k * 104729) % 1000) / 1000, [, dark, light] = look(t);
  const s = svg("svg", {class: "art", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true", style: tint(t)},
    svg("defs", {}, svg("linearGradient", {id, x1: 0, y1: 0, x2: 1, y2: 1}, svg("stop", {offset: 0, "stop-color": dark}), svg("stop", {offset: 1, "stop-color": light}))),
    svg("rect", {width: W, height: H, fill: `url(#${id})`}));
  if (!square) {
    for (let k = 1; k < 5; k++) s.append(svg("circle", {cx: r(k) * W, cy: r(k + 9) * H, r: 40 + r(k + 5) * 90, fill: k % 2 ? "#fff" : dark, opacity: .13}));
    s.append(strokes(t, 1, {transform: `translate(${330 + r(3) * 60} ${-60 + r(4) * 40}) rotate(${-14 + r(6) * 28} 130 130) scale(11)`, opacity: .2}));
  }
  s.append(strokes(t, 1.5, {transform: `translate(${W / 2 - 50} ${H / 2 - 50}) scale(4.17)`}));
  return s;
}
function mix(parts) {
  return el("div.mix", {"aria-hidden": "true"}, parts.map(([t, n]) => el("i", {style: `flex:${n};${tint(t)}`})));
}

/* ---------- readers ---------- */
const ME = "me";
let D, SHOWN = null;
const reader = key => key === ME ? {key: ME, count: 0, topics: []} : D.readers.find(r => r.key === key);
const label = r => r.key === ME ? "Tài khoản của bạn" : {topic: "Mê " + name(r.topic), few: "Đọc rất ít", two: "Hai sở thích", wide: "Đọc đủ thứ"}[r.kind];
const main = r => r.topic || (r.topics[0] || ["news"])[0];
function avatar(r) {
  const [, dark, light] = r.key === ME ? [0, "#1668d6", "#79b0ff"] : look(main(r));
  const k = r.key === ME ? 0 : Number(r.key), skin = ["#f6d3b8", "#e9b993", "#c98f66", "#9b6a47"][k % 4], hair = ["#2b2320", "#5a3b28", "#8a5a2b", "#3b3f4a", "#a63f2d"][k % 5];
  const face = svg("svg", {viewBox: "0 0 64 64", "aria-hidden": "true"}, svg("circle", {cx: 32, cy: 32, r: 32, fill: light}));
  if (r.key === ME) face.append(svg("circle", {cx: 32, cy: 24, r: 11, fill: "#fff"}), svg("path", {d: "M11 56a21 19 0 0 1 42 0 32 32 0 0 1-42 0z", fill: "#fff"}));
  else face.append(svg("path", {d: "M10 55a22 18 0 0 1 44 0 32 32 0 0 1-44 0z", fill: dark}), svg("rect", {x: 27, y: 33, width: 10, height: 10, rx: 4, fill: skin}), svg("circle", {cx: 32, cy: 26, r: 12, fill: skin}),
    svg("path", {d: ["M19 26a13 13 0 0 1 26 0c-4-6-8-7-13-7s-9 1-13 7z", "M19 30c-3-20 29-20 26 0-1-7-5-10-10-10-6 3-12 2-16 10z", "M20 23a12 11 0 0 1 24 0c-8-3-16-3-24 0z"][k % 3], fill: hair}));
  return el("span.av", {style: `--a:${dark}`}, face, r.key !== ME && el("i", {}, icon(main(r))));
}
// Clicks made in the demo live in this browser, per reader, and survive a reload.
const slot = key => `demo-${D.version}-${key}`;
function clicks(key) {
  try { const v = JSON.parse(localStorage.getItem(slot(key))); return Array.isArray(v) ? v : []; } catch { return []; }
}
const save = (key, list) => list.length ? localStorage.setItem(slot(key), JSON.stringify(list)) : localStorage.removeItem(slot(key));
async function api(path, body) {
  const r = await fetch(path, body && {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.status);
  return data;
}

/* ---------- home: topics, then readers ---------- */
function home(root, chosen) {
  const people = el("div.people"), title = el("h2", {}, ""), all = el("button", {onclick: () => pick(null)}, "Xem tất cả người đọc");
  const cards = D.topics.map(t => el("button.topic", {onclick: () => { pick(t.id); title.scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"}); }}, art(t.id), el("div", {}, el("b", {}, name(t.id)),
    el("span", {}, `${num(t.articles)} bài`), el("span", {}, t.readers < 100 ? `${num(t.readers)} người đọc, rất ít dữ liệu` : `${num(t.readers)} người đọc`))));
  function pick(topic) {
    chosen = topic;
    cards.forEach((c, i) => c.setAttribute("aria-pressed", String(D.topics[i].id === topic)));
    const share = r => (r.topics.find(([t]) => t === topic) || [0, 0])[1];
    const list = topic ? D.readers.filter(share).sort((a, b) => share(b) / b.count - share(a) / a.count) : D.readers;
    title.textContent = topic ? `Người đọc từng xem ${name(topic)}` : "Chọn một người đọc để vào bảng tin của họ";
    all.hidden = !topic;
    people.replaceChildren(...list.map(r => el("a.person.card", {href: "#/u/" + r.key}, avatar(r), el("div", {}, el("h3", {}, label(r)),
      el("p.small.soft", {}, topic ? `${share(r)} trong ${r.count} tin đã đọc là ${name(topic)}` : `Đã đọc ${r.count} tin: ${r.topics.slice(0, 2).map(([t]) => name(t)).join(", ")}`), mix(r.topics)))));
    if (!list.length) people.append(el("p.card.empty", {style: "grid-column:1/-1"}, "Trong 17 người đọc mẫu chưa có ai từng xem chủ đề này."));
  }
  root.append(el("div.home", {}, el("h1", {}, "Hôm nay bạn muốn đọc gì?"), el("p.soft", {}, `${D.topics.length} chủ đề có trong dữ liệu MIND-small. Chọn một chủ đề để xem ai đang quan tâm.`), el("div.topics", {}, cards),
    el("h2", {}, "Tự thử với tài khoản trống"), el("div.card.me", {}, avatar(reader(ME)), el("div", {}, el("h3", {}, "Tài khoản của bạn"), el("p.soft", {}, clicks(ME).length ? `Đã đọc ${clicks(ME).length} tin trong demo.` : "Chưa đọc tin nào. Đọc vài tin rồi tải lại trang để xem gợi ý đổi theo.")), el("a", {href: "#/u/me"}, el("button.blue", {tabindex: -1}, "Vào tài khoản"))),
    title, people, el("p", {style: "margin-top:14px"}, all)));
  pick(chosen);
}

/* ---------- feed of one reader ---------- */
async function feed(root, key) {
  const r = reader(key), mine = SHOWN = {}, read = clicks(key);
  let data;
  try { data = await api("/api/page", {reader: key, clicks: read}); }
  catch (e) {
    if (SHOWN !== mine) return;
    root.append(el("div.card.empty", {style: "max-width:620px;margin:40px auto"}, el("p", {}, "Không tải được bảng tin: " + e.message), el("p", {style: "margin-top:12px"}, el("button", {onclick: () => { save(key, []); location.reload(); }}, "Xóa tin vừa đọc và tải lại"))));
    return;
  }
  if (SHOWN !== mine) return;
  const base = data.history, fresh = data.clicked.slice(), loaded = read.length;
  const who = el("aside.side.card.who"), past = el("aside.side.card.past"), list = el("div"), tabs = el("div.tabs.card", {role: "group", "aria-label": "Nguồn tin"});
  const counts = () => { const c = {}; [...base, ...fresh].forEach(n => { c[n.category] = (c[n.category] || 0) + 1; }); return Object.entries(c).sort((a, b) => b[1] - a[1]); };
  const isRead = n => [...base, ...fresh].some(x => x.title === n.title);
  function sides() {
    const total = base.length + fresh.length, parts = counts();
    who.replaceChildren(avatar(r), el("h2", {}, label(r)), el("p.soft", {}, total ? `Đã đọc ${total} tin` : "Chưa đọc tin nào"),
      el("div.taste", {}, parts.slice(0, 6).map(([t, n]) => el("div", {}, el("p", {}, el("span", {}, name(t)), el("span.soft", {}, n)), el("div.mix", {}, el("i", {style: `flex:${n};${tint(t)}`}), el("span", {style: `flex:${total - n}`}))))),
      key === ME ? "" : el("p.small.soft", {style: "margin-top:18px"}, `Mã ${r.user} trong MIND. ${r.in_training ? "Từng có mặt khi huấn luyện G5." : "G5 chưa từng gặp khi huấn luyện."}`));
    past.replaceChildren(el("div.top", {}, el("h2", {}, "Lịch sử đọc"), fresh.length > 0 && el("button.red", {onclick: clear}, key === ME ? "Xóa hết lịch sử" : `Bỏ ${fresh.length} tin vừa đọc`)),
      total ? el("ul.hist", {}, [...fresh.map(n => [n, true]), ...base.map(n => [n, false])].reverse().sort((a, b) => b[1] - a[1]).map(([n, isNew]) =>
        el("li" + (isNew ? ".new" : ""), {}, art(n.category, n.id, true), el("div", {}, n.title, el("small", {}, (isNew ? "Vừa đọc · " : "") + name(n.category)))))) : el("p.soft", {}, "Tin bạn đọc sẽ hiện ở đây."));
    const bar = $("#bar"), pending = fresh.length - loaded;
    bar.hidden = pending <= 0;
    bar.replaceChildren(el("span", {}, `Vừa đọc ${pending} tin mới`), el("button.blue", {onclick: () => location.reload()}, "Tải lại bảng tin"));
  }
  function clear() { save(key, []); location.reload(); }
  function post(n, position) {
    const same = (counts().find(([t]) => t === n.category) || [0, 0])[1], button = el("button", {onclick: open});
    const node = el("article.post.card", {}, el("div.head", {}, el("span.dot", {style: tint(n.category)}, icon(n.category)), el("div", {}, el("strong", {style: "font-weight:600"}, name(n.category)), el("div.small.soft", {}, position ? `Gợi ý số ${position}` : "Tin trong chủ đề"))),
      el("div.text", {}, el("h3", {lang: "en"}, n.title), n.abstract && el("p", {lang: "en"}, n.abstract)), art(n.category, n.id),
      position > 0 && same > 0 && el("p.why", {}, `Lịch sử có ${same} tin ${name(n.category)}`), el("div.act", {}, button));
    function paint() { const done = isRead(n); node.classList.toggle("done", done); button.disabled = done; button.textContent = done ? "✓ Đã đọc" : "Đọc tin này"; }
    function open() {
      if (isRead(n) || fresh.length >= 200) return;
      fresh.push(n); save(key, fresh.map(x => x.id)); paint(); sides();
    }
    paint();
    return node;
  }
  function shift() {
    const row = (title, parts) => [el("dt", {}, title), el("dd", {}, mix(parts), el("div.keys", {}, parts.map(([t, n]) => el("span", {style: tint(t)}, `${name(t)} ${n}`))))];
    return el("section.shift.card", {}, el("h2", {}, `Gợi ý sau khi đọc thêm ${loaded} tin`), el("p.soft", {}, "Chủ đề của 10 tin được gợi ý"), el("dl", {}, row("Trước", data.before), row("Bây giờ", data.now)));
  }
  let tab = null;
  async function show(topic) {
    tab = topic;
    [...tabs.children].forEach(b => b.setAttribute("aria-pressed", String((b.dataset.topic || null) === topic)));
    if (!topic) {
      list.replaceChildren(...(loaded ? [shift()] : key === ME ? [el("p.note.card", {}, "Bạn chưa đọc tin nào nên đây là gợi ý mặc định của G5. Chọn một chủ đề ở trên, đọc khoảng 5 tin rồi tải lại trang.")] : []), ...data.feed.map((n, i) => post(n, i + 1)));
      return;
    }
    let items;
    try { items = await api("/api/topic/" + topic); } catch (e) { items = null; }
    if (tab !== topic || SHOWN !== mine) return;
    list.replaceChildren(items && items.length ? el("p.note.card.soft", {}, `Tin ${name(topic)} được bấm nhiều nhất trong 24 giờ trước ngày 15/11, không qua model.`) : el("p.note.card.soft", {}, items ? "Ngày 15/11 không có tin nào thuộc chủ đề này." : "Không tải được chủ đề này."), ...(items || []).map(n => post(n, 0)));
  }
  tabs.append(el("button", {onclick: () => show(null)}, "Dành cho bạn"), ...D.topics.map(t => el("button", {"data-topic": t.id, onclick: () => show(t.id)}, name(t.id))));
  const stories = el("nav.stories", {"aria-label": "Đổi người đọc"}, [reader(ME), ...D.readers].map((x, i) => el("a.story", {href: "#/u/" + x.key, "aria-current": x.key === key ? "page" : null, style: tint(main(x))}, art(main(x), i * 31 + 5, true), avatar(x), el("b", {}, label(x)))));
  root.append(el("div.page", {}, who, el("div", {}, stories, tabs, list), past));
  const here = stories.querySelector("[aria-current]");
  stories.scrollLeft = here.offsetLeft - stories.clientWidth / 2 + 54;
  sides(); show(null);
}

function route() {
  const [, page, key] = location.hash.split("/"), root = $("#main"), known = page === "u" && reader(key);
  SHOWN = null; $("#bar").hidden = true; root.replaceChildren(); scrollTo(0, 0);
  $("#account").replaceChildren(...(known ? [Object.assign(avatar(known), {style: `width:40px;height:40px;--a:${look(main(known))[1]}`}), el("span", {}, label(known)), el("a", {href: "#/"}, el("button", {tabindex: -1}, "Đổi người đọc"))] : [el("a", {href: "#/u/me"}, el("button.blue", {tabindex: -1}, "Vào tài khoản trống"))]));
  if (known) feed(root, key); else home(root, null);
}
history.scrollRestoration = "manual";
api("/api/init").then(d => { D = d; addEventListener("hashchange", route); route(); })
  .catch(e => $("#main").replaceChildren(el("p.empty", {}, "Không kết nối được demo: " + e.message)));
