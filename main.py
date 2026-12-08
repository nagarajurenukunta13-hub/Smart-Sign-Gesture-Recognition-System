"""SignSense - Smart Sign Gesture Recognition System (Python / OpenCV / MediaPipe / CustomTkinter)"""
import json, os, time, random, threading, csv
from datetime import datetime, timedelta
import cv2, numpy as np, mediapipe as mp, customtkinter as ctk
from PIL import Image
from tkinter import filedialog, messagebox
try: import pyttsx3
except Exception: pyttsx3 = None

ACC, TEAL = "#E8426B", "#14A28F"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.makedirs(DATA, exist_ok=True)
WORDS = {"HELLO":("🖐","Hello","Open palm"),"YES":("✊","Yes","Closed fist"),"GOOD":("👍","Good","Thumb up"),"BAD":("👎","Bad","Thumb down"),
 "OK":("👌","Okay","Thumb+index circle"),"PEACE":("✌","Peace","Index+middle"),"POINT":("☝","You","Index only"),"THREE":("3️⃣","Three","3 fingers"),
 "FOUR":("4️⃣","Four","4 fingers"),"LOVE":("🤟","I love you","Thumb,index,pinky"),"CALL":("🤙","Call me","Thumb+pinky"),"I":("🤞","I","Pinky only"),"L":("👆","Look","L shape")}
LET = [chr(c) for c in range(65, 91)]
def info(k): return WORDS.get(k) or (k, k, "letter")
def is_letter(k): return k not in WORDS
def load(n, d):
    try:
        with open(os.path.join(DATA, n + ".json")) as f: return json.load(f)
    except Exception: return d
def save(n, v):
    with open(os.path.join(DATA, n + ".json"), "w") as f: json.dump(v, f)
def fmt(s): return f"{int(s//60):02d}:{int(s%60):02d}"
def text_of(ev):
    t = ""
    for e in ev:
        t += e["k"] if is_letter(e["k"]) else (" " if t and not t.endswith(" ") else "") + info(e["k"])[1] + " "
    return t.strip()
def speak(t):
    if not pyttsx3 or not t: return
    def r():
        try: e = pyttsx3.init(); e.say(t); e.runAndWait()
        except Exception: pass
    threading.Thread(target=r, daemon=True).start()

# ---------------- recognition engine ----------------
def d(a, b): return float(np.linalg.norm(a - b))
def feat(p): s = d(p[0], p[9]) or 1; return ((p - p[0]) / s).flatten()
def rule(p):
    palm = d(p[0], p[9])
    th = d(p[4], p[17]) > d(p[3], p[17]) * 1.05 and d(p[4], p[5]) > palm * .6
    i, m, r, k = [d(p[t], p[0]) > d(p[j], p[0]) * 1.08 for t, j in ((8, 6), (12, 10), (16, 14), (20, 18))]
    if d(p[4], p[8]) < palm * .38 and m and r and k: return "OK"
    key = "".join(str(int(x)) for x in (th, i, m, r, k))
    return {"11111":"HELLO","00000":"YES","01000":"POINT","01100":"PEACE","01110":"THREE","01111":"FOUR","11001":"LOVE",
            "10001":"CALL","00001":"I","11000":"L","10000":"GOOD" if p[4][1] < p[0][1] else "BAD"}.get(key)
class Model:
    def __init__(s): s.S = load("samples", {}); s.rebuild()
    def rebuild(s):
        s.lab = [k for k in s.S for _ in s.S[k]]
        s.mat = np.array([v for k in s.S for v in s.S[k]], dtype=float) if s.lab else None
    def add(s, k, f): s.S.setdefault(k, []).append([round(float(x), 4) for x in f])
    def commit(s): save("samples", s.S); s.rebuild()
    def predict(s, p):
        if s.mat is not None:
            dist = np.linalg.norm(s.mat - feat(p), axis=1); idx = np.argsort(dist)[:5]
            if dist[idx[0]] < .75:
                votes = {}
                for i in idx: votes[s.lab[i]] = votes.get(s.lab[i], 0) + 1
                return max(votes, key=votes.get)
        return rule(p)
class Stab:
    def __init__(s, n=9, need=6): s.b, s.n, s.need = [], n, need
    def push(s, l):
        s.b.append(l); s.b = s.b[-s.n:]
        c = {}
        for x in s.b:
            if x: c[x] = c.get(x, 0) + 1
        if c:
            k = max(c, key=c.get)
            if c[k] >= s.need: return k, round(c[k] / len(s.b) * 100)
        return None, 0
    def reset(s): s.b = []
class Hold:
    def __init__(s, need, commit): s.need, s.commit, s.cand, s.since, s.locked = need, commit, None, 0, None
    def __call__(s, v, seen):
        lab, conf = v
        if not seen: s.locked = s.cand = None; return 0, False
        if not lab: s.cand = None; return 0, False
        if lab != s.cand:
            s.cand, s.since = lab, time.time()
            if s.locked != lab: s.locked = None
        if s.locked == lab: return 1, True
        pct = min(1, (time.time() - s.since) / s.need())
        if pct >= 1: s.locked = lab; s.commit(lab, conf)
        return pct, False

# ---------------- UI helpers ----------------
def card(parent, **kw): return ctk.CTkFrame(parent, corner_radius=16, border_width=1, border_color=("#DDE2EE", "#2D3360"), **kw)
def stat(parent, val, label):
    f = card(parent); ctk.CTkLabel(f, text=str(val), font=("Segoe UI", 30, "bold")).pack(anchor="w", padx=16, pady=(12, 0))
    ctk.CTkLabel(f, text=label, text_color="gray").pack(anchor="w", padx=16, pady=(0, 12)); return f
def bars(parent, rows, empty="No data yet."):
    for w in parent.winfo_children(): w.destroy()
    if not rows: ctk.CTkLabel(parent, text=empty, text_color="gray").pack(anchor="w", padx=14, pady=6); return
    m = max(v for _, v in rows) or 1
    for n, v in rows:
        r = ctk.CTkFrame(parent, fg_color="transparent"); r.pack(fill="x", padx=14, pady=3)
        ctk.CTkLabel(r, text=n, width=120, anchor="w").pack(side="left")
        b = ctk.CTkProgressBar(r, progress_color=TEAL, height=10); b.set(v / m); b.pack(side="left", fill="x", expand=True, padx=8)
        ctk.CTkLabel(r, text=str(v), width=34).pack(side="left")
def title(parent, t, **kw): return ctk.CTkLabel(parent, text=t, font=("Segoe UI", 17, "bold"), **kw)
def video_box(parent):
    v = ctk.CTkLabel(parent, text="📷  Camera is off\nPress Start camera and show your hand.", width=640, height=480, fg_color="#0E1124", corner_radius=12, text_color="#B8BFE6")
    v.pack(padx=14, pady=(0, 10)); return v

class Page(ctk.CTkFrame):
    def __init__(s, app): super().__init__(app.body, fg_color="transparent"); s.A = app; s.build()
    def on_show(s): pass
    def on_hide(s): pass

# ---------------- pages ----------------
class Home(Page):
    def build(s):
        ctk.CTkLabel(s, text="Sign language, spoken out loud.", font=("Segoe UI", 38, "bold")).pack(anchor="w", padx=10, pady=(20, 4))
        ctk.CTkLabel(s, text="Reads hand signs through your webcam, turns them into words and letters, and speaks them.\nTrain your own alphabet, practice, and track progress.", justify="left", text_color="gray", font=("Segoe UI", 15)).pack(anchor="w", padx=10)
        r = ctk.CTkFrame(s, fg_color="transparent"); r.pack(anchor="w", padx=10, pady=16)
        ctk.CTkButton(r, text="Start recognising", fg_color=ACC, hover_color="#c93359", command=lambda: s.A.show("Recognize")).pack(side="left", padx=(0, 8))
        ctk.CTkButton(r, text="Train the alphabet", fg_color="transparent", border_width=1, text_color=("black", "white"), command=lambda: s.A.show("Train")).pack(side="left")
        s.st = ctk.CTkFrame(s, fg_color="transparent"); s.st.pack(fill="x", padx=10)
        g = ctk.CTkFrame(s, fg_color="transparent"); g.pack(fill="x", padx=10, pady=16)
        for i, (n, e, t) in enumerate([("Recognize","📷","Live words & letters, sentence builder, voice"),("Train","🔤","Teach it every letter A–Z with your own hand"),("Practice","🎯","10-round sign challenge with score"),("Dashboard","📊","Usage, accuracy, daily activity"),("Recordings","🎞","Saved sessions with transcripts")]):
            c = card(g); c.grid(row=i // 3, column=i % 3, padx=6, pady=6, sticky="nsew"); g.columnconfigure(i % 3, weight=1)
            ctk.CTkLabel(c, text=e, font=("Segoe UI", 30)).pack(anchor="w", padx=14, pady=(12, 0)); ctk.CTkLabel(c, text=n, font=("Segoe UI", 17, "bold")).pack(anchor="w", padx=14)
            ctk.CTkLabel(c, text=t, text_color="gray", wraplength=260, justify="left").pack(anchor="w", padx=14, pady=(0, 6))
            ctk.CTkButton(c, text="Open", width=70, command=lambda n=n: s.A.show(n)).pack(anchor="w", padx=14, pady=(0, 12))
    def on_show(s):
        for w in s.st.winfo_children(): w.destroy()
        S = load("sessions", []); n = sum(len(x["events"]) for x in S); tr = sum(len(v) for v in s.A.model.S.values())
        for i, (v, l) in enumerate([(len(S), "Sessions saved"), (n, "Signs recognised"), (tr, "Training samples"), (load("best", 0), "Best practice score")]):
            stat(s.st, v, l).grid(row=0, column=i, padx=6, sticky="ew"); s.st.columnconfigure(i, weight=1)

class Recognize(Page):
    def build(s):
        L = card(s); L.pack(side="left", padx=(0, 10), pady=4, anchor="n"); R = card(s); R.pack(side="left", fill="both", expand=True, pady=4)
        title(L, "Live camera").pack(anchor="w", padx=14, pady=10); s.view = video_box(L)
        s.badge = ctk.CTkLabel(L, text="–", font=("Segoe UI", 24, "bold")); s.badge.pack(anchor="w", padx=14)
        s.info = ctk.CTkLabel(L, text="", text_color="gray"); s.info.pack(anchor="w", padx=14)
        s.bar = ctk.CTkProgressBar(L, progress_color=TEAL); s.bar.set(0); s.bar.pack(fill="x", padx=14, pady=6)
        c = ctk.CTkFrame(L, fg_color="transparent"); c.pack(fill="x", padx=10, pady=8)
        s.btn = ctk.CTkButton(c, text="Start camera", fg_color=ACC, hover_color="#c93359", command=s.toggle); s.btn.pack(side="left", padx=4)
        s.hold_t = ctk.CTkSlider(c, from_=0.5, to=2.5, width=120); s.hold_t.set(1.1); s.hold_t.pack(side="left", padx=8)
        ctk.CTkLabel(c, text="hold").pack(side="left")
        s.spk = ctk.CTkCheckBox(c, text="Speak"); s.spk.select(); s.spk.pack(side="left", padx=8)
        s.vid = ctk.CTkCheckBox(c, text="Save video"); s.vid.pack(side="left")
        title(R, "Sentence builder").pack(anchor="w", padx=14, pady=10)
        s.box = ctk.CTkTextbox(R, height=120, font=("Segoe UI", 24, "bold"), wrap="word"); s.box.pack(fill="x", padx=14)
        r = ctk.CTkFrame(R, fg_color="transparent"); r.pack(fill="x", padx=10, pady=8)
        for t, f in [("🔊 Speak", lambda: speak(s.text)), ("Space", lambda: s.edit(s.text + " ")), ("⌫ Undo", s.undo), ("Clear", lambda: s.edit("")), ("Copy", s.copy)]:
            ctk.CTkButton(r, text=t, width=80, command=f).pack(side="left", padx=3)
        title(R, "Recognised this session").pack(anchor="w", padx=14, pady=(14, 4)); s.ch = ctk.CTkFrame(R, fg_color="transparent"); s.ch.pack(fill="x")
        s.text, s.hist, s.counts, s.stab, s.on = "", [], {}, Stab(), False
        s.hold = Hold(lambda: s.hold_t.get(), s.commit); s.render()
    def render(s): s.box.delete("1.0", "end"); s.box.insert("1.0", s.text or "Hold a sign steady and it is added here.")
    def edit(s, t): s.hist.append(s.text); s.text = t; s.render()
    def undo(s):
        if s.hist: s.text = s.hist.pop(); s.render()
    def copy(s): s.clipboard_clear(); s.clipboard_append(s.text)
    def commit(s, k, c):
        i = info(k); t = s.text + (k if is_letter(k) else (" " if s.text and not s.text.endswith(" ") else "") + i[1] + " ")
        s.edit(t); s.counts[k] = s.counts.get(k, 0) + 1
        if s.sess: s.sess["events"].append({"t": int((time.time() - s.t0) * 1000), "k": k, "c": c})
        bars(s.ch, [(info(k)[0] + " " + info(k)[1], v) for k, v in sorted(s.counts.items(), key=lambda x: -x[1])][:8])
        if s.spk.get(): speak(i[1])
    def toggle(s):
        if s.on: return s.stop()
        if not s.A.cam_start(s): return
        s.on, s.sess, s.t0, s.counts = True, {"id": int(time.time() * 1000), "start": int(time.time() * 1000), "events": []}, time.time(), {}
        if s.vid.get():
            s.A.writer = cv2.VideoWriter(os.path.join(DATA, f"session_{s.sess['id']}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
        s.btn.configure(text="Stop & save session", fg_color="#1B2140")
    def stop(s):
        s.A.cam_stop(); s.on = False; s.btn.configure(text="Start camera", fg_color=ACC)
        s.view.configure(image=None, text="📷  Camera is off")
        if s.sess and s.sess["events"]:
            s.sess["end"] = int(time.time() * 1000); s.sess["text"] = text_of(s.sess["events"])
            a = load("sessions", []); a.append(s.sess); save("sessions", a)
            messagebox.showinfo("SignSense", "Session saved to Recordings")
        s.sess = None
    def on_hide(s):
        if s.on: s.stop()
    def on_frame(s, lms):
        lab = s.A.model.predict(lms[0]) if lms else None
        v = s.stab.push(lab)
        if not lms: s.stab.reset()
        pct, done = s.hold(v, bool(lms)); s.bar.set(pct)
        if v[0]: i = info(v[0]); s.badge.configure(text=f"{i[0]}  {i[1]}"); s.info.configure(text="Added ✓ – change sign for next" if done else f"Confidence {v[1]}%")
        else: s.badge.configure(text="Unknown sign" if lms else "Show your hand"); s.info.configure(text="")
    sess = None

class Train(Page):
    def build(s):
        L = card(s); L.pack(side="left", padx=(0, 10), pady=4, anchor="n"); R = card(s); R.pack(side="left", fill="both", expand=True, pady=4)
        title(L, "Camera").pack(anchor="w", padx=14, pady=10); s.view = video_box(L)
        s.live = ctk.CTkLabel(L, text="Live prediction: –", font=("Segoe UI", 16)); s.live.pack(anchor="w", padx=14)
        c = ctk.CTkFrame(L, fg_color="transparent"); c.pack(fill="x", padx=10, pady=8)
        s.btn = ctk.CTkButton(c, text="Start camera", fg_color=ACC, command=s.toggle); s.btn.pack(side="left", padx=4)
        s.cap = ctk.CTkButton(c, text="Capture 30 samples", state="disabled", command=s.capture); s.cap.pack(side="left", padx=4)
        title(R, "Letters and words").pack(anchor="w", padx=14, pady=10); s.grid_f = ctk.CTkFrame(R, fg_color="transparent"); s.grid_f.pack(padx=10)
        r = ctk.CTkFrame(R, fg_color="transparent"); r.pack(pady=10)
        for t, f in [("Clear this sign", s.clr), ("Clear all", s.clr_all), ("Export JSON", s.exp), ("Import JSON", s.imp)]: ctk.CTkButton(r, text=t, width=100, command=f).pack(side="left", padx=3)
        s.sum = ctk.CTkLabel(R, text="", text_color="gray"); s.sum.pack(anchor="w", padx=14)
        ctk.CTkLabel(R, text="Tip: vary hand distance slightly while capturing. J and Z: train the final pose.", text_color="gray", wraplength=420, justify="left").pack(anchor="w", padx=14, pady=6)
        s.sel, s.n, s.cur, s.on = "A", 0, None, False; s.draw()
    def draw(s):
        for w in s.grid_f.winfo_children(): w.destroy()
        S = s.A.model.S
        for i, k in enumerate(LET + list(WORDS)):
            ok = len(S.get(k, [])) > 0; lab = k if is_letter(k) else info(k)[0]
            ctk.CTkButton(s.grid_f, text=f"{lab}\n{len(S.get(k, [])) or '–'}", width=60, height=50, fg_color=(ACC if k == s.sel else (TEAL if ok else "#8890B5")),
                          command=lambda k=k: s.pick(k)).grid(row=i // 8, column=i % 8, padx=3, pady=3)
        s.sum.configure(text=f"{sum(1 for l in LET if S.get(l))}/26 letters trained · {sum(len(v) for v in S.values())} samples")
        s.cap.configure(text=f"Capture 30 samples for {info(s.sel)[1]}")
    def pick(s, k): s.sel = k; s.draw()
    def toggle(s):
        if s.on: s.A.cam_stop(); s.on = False; s.btn.configure(text="Start camera"); s.cap.configure(state="disabled"); s.view.configure(image=None, text="📷  Camera is off"); return
        if s.A.cam_start(s): s.on = True; s.btn.configure(text="Stop camera"); s.cap.configure(state="normal")
    def on_hide(s):
        if s.on: s.toggle()
    def capture(s):
        if s.cur is None: return messagebox.showinfo("SignSense", "Show your hand first")
        s.n = 30; s.cap.configure(state="disabled")
    def on_frame(s, lms):
        s.cur = lms[0] if lms else None
        p = s.A.model.predict(lms[0]) if lms else None
        s.live.configure(text="Live prediction: " + (info(p)[1] if p else "–"))
        if s.n > 0 and lms:
            s.A.model.add(s.sel, feat(lms[0])); s.n -= 1
            if s.n == 0: s.A.model.commit(); s.draw(); s.cap.configure(state="normal")
    def clr(s): s.A.model.S.pop(s.sel, None); s.A.model.commit(); s.draw()
    def clr_all(s):
        if messagebox.askyesno("SignSense", "Delete all training data?"): s.A.model.S = {}; s.A.model.commit(); s.draw()
    def exp(s):
        f = filedialog.asksaveasfilename(defaultextension=".json", initialfile="signsense_model.json")
        if f: json.dump(s.A.model.S, open(f, "w"))
    def imp(s):
        f = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if f: s.A.model.S = json.load(open(f)); s.A.model.commit(); s.draw()

class Practice(Page):
    def build(s):
        L = card(s); L.pack(side="left", padx=(0, 10), pady=4, anchor="n"); R = card(s); R.pack(side="left", fill="both", expand=True, pady=4)
        title(L, "Camera").pack(anchor="w", padx=14, pady=10); s.view = video_box(L)
        c = ctk.CTkFrame(L, fg_color="transparent"); c.pack(pady=8)
        s.btn = ctk.CTkButton(c, text="Start challenge", fg_color=ACC, command=s.start); s.btn.pack(side="left", padx=4)
        ctk.CTkButton(c, text="Skip", command=s.skip).pack(side="left", padx=4)
        title(R, "Make this sign").pack(anchor="w", padx=14, pady=10)
        s.tg = ctk.CTkLabel(R, text="?", font=("Segoe UI", 110, "bold")); s.tg.pack(pady=10)
        s.hint = ctk.CTkLabel(R, text="Round 0 / 10", text_color="gray"); s.hint.pack()
        s.hb = ctk.CTkProgressBar(R, progress_color=TEAL); s.hb.set(0); s.hb.pack(fill="x", padx=20, pady=10)
        g = ctk.CTkFrame(R, fg_color="transparent"); g.pack(fill="x", padx=10); s.sv = {}
        for i, n in enumerate(["Score", "Streak", "Seconds left", "Best"]):
            f = stat(g, 0, n); f.grid(row=0, column=i, padx=4, sticky="ew"); g.columnconfigure(i, weight=1); s.sv[n] = f.winfo_children()[0]
        s.stab, s.rnd, s.score, s.streak, s.tl, s.target, s.play, s.on = Stab(), 0, 0, 0, 15, None, False, False
        s.hold = Hold(lambda: .8, s.hit)
    def ui(s): s.sv["Score"].configure(text=s.score); s.sv["Streak"].configure(text=s.streak); s.sv["Seconds left"].configure(text=s.tl); s.sv["Best"].configure(text=load("best", 0))
    def hit(s, k, c):
        if s.play and k == s.target: s.score += 10 + s.tl; s.streak += 1; s.next()
    def start(s):
        if not s.on:
            if not s.A.cam_start(s): return
            s.on = True
        s.pool = list(dict.fromkeys(list(s.A.model.S) + list(WORDS)))
        s.rnd, s.score, s.streak, s.play = 0, 0, 0, True; s.btn.configure(text="Restart"); s.next(); s.tick()
    def tick(s):
        if not s.play: return
        s.tl -= 1
        if s.tl <= 0: s.streak = 0; s.next()
        s.ui(); s.after(1000, s.tick)
    def skip(s):
        if s.play: s.streak = 0; s.next()
    def next(s):
        if s.rnd >= 10:
            s.play = False; b = max(s.score, load("best", 0)); save("best", b); h = load("practice", []); h.append({"t": int(time.time() * 1000), "score": s.score}); save("practice", h)
            s.tg.configure(text="🏁"); s.hint.configure(text=f"Finished! Final score {s.score}"); s.btn.configure(text="Play again"); s.ui(); return
        s.rnd += 1; s.tl = 15; s.target = random.choice(s.pool); i = info(s.target)
        s.tg.configure(text=s.target if is_letter(s.target) else i[0]); s.hint.configure(text=f"Round {s.rnd} / 10 · " + (f"Letter {s.target}" if is_letter(s.target) else f"{i[1]} – {i[2]}")); s.ui()
    def on_hide(s):
        s.play = False
        if s.on: s.A.cam_stop(); s.on = False; s.view.configure(image=None, text="📷  Camera is off")
    def on_frame(s, lms):
        v = s.stab.push(s.A.model.predict(lms[0]) if lms else None)
        if not lms: s.stab.reset()
        s.hb.set(s.hold(v, bool(lms))[0])

class Dashboard(Page):
    def build(s):
        top = ctk.CTkFrame(s, fg_color="transparent"); top.pack(fill="x")
        ctk.CTkLabel(top, text="Dashboard", font=("Segoe UI", 28, "bold")).pack(side="left", padx=10)
        ctk.CTkButton(top, text="Clear all data", width=110, command=s.wipe).pack(side="right", padx=4); ctk.CTkButton(top, text="Load demo data", width=120, command=s.demo).pack(side="right", padx=4)
        s.sc = ctk.CTkScrollableFrame(s, fg_color="transparent"); s.sc.pack(fill="both", expand=True)
    def on_show(s):
        for w in s.sc.winfo_children(): w.destroy()
        S = load("sessions", []); ev = [e for x in S for e in x["events"]]; T = s.A.model.S; P = load("practice", [])
        avg = round(sum(e["c"] for e in ev) / len(ev)) if ev else 0; tm = sum((x["end"] - x["start"]) / 1000 for x in S)
        r = ctk.CTkFrame(s.sc, fg_color="transparent"); r.pack(fill="x")
        for i, (v, l) in enumerate([(len(S), "Sessions"), (len(ev), "Signs recognised"), (f"{avg}%", "Avg confidence"), (fmt(tm), "Total time"), (f"{sum(1 for l in LET if T.get(l))}/26", "Letters trained")]):
            stat(r, v, l).grid(row=0, column=i, padx=5, pady=5, sticky="ew"); r.columnconfigure(i, weight=1)
        g = ctk.CTkFrame(s.sc, fg_color="transparent"); g.pack(fill="x")
        def panel(n, i):
            c = card(g); c.grid(row=i // 2, column=i % 2, padx=5, pady=5, sticky="nsew"); g.columnconfigure(i % 2, weight=1); title(c, n).pack(anchor="w", padx=14, pady=10)
            f = ctk.CTkFrame(c, fg_color="transparent"); f.pack(fill="x", pady=(0, 10)); return f
        cnt = {}
        for e in ev: cnt[e["k"]] = cnt.get(e["k"], 0) + 1
        bars(panel("Most used signs", 0), [(info(k)[0] + " " + info(k)[1], v) for k, v in sorted(cnt.items(), key=lambda x: -x[1])[:8]], "Run a recognition session first.")
        days = [datetime.now() - timedelta(days=i) for i in range(6, -1, -1)]
        bars(panel("Signs per day (last 7 days)", 1), [(x.strftime("%a %d"), sum(len(q["events"]) for q in S if datetime.fromtimestamp(q["start"] / 1000).date() == x.date())) for x in days])
        L = sum(1 for e in ev if is_letter(e["k"]))
        f = panel("Letters vs words · confidence", 2); bars(f, [("Letters", L), ("Words", len(ev) - L), ("Conf ≥90%", sum(e["c"] >= 90 for e in ev)), ("Conf 75-89%", sum(75 <= e["c"] < 90 for e in ev)), ("Conf <75%", sum(e["c"] < 75 for e in ev))])
        bars(panel("Practice scores", 3), [(f"Game {len(P) - min(8, len(P)) + i + 1}", p["score"]) for i, p in enumerate(P[-8:])], "Play the Practice challenge.")
        a = panel("Alphabet training progress", 4); a.configure(); 
        for i, l in enumerate(LET): ctk.CTkLabel(a, text=f"{l}\n{len(T.get(l, [])) or '–'}", width=34, fg_color=TEAL if T.get(l) else ("#E4E8F3", "#242950"), corner_radius=8, text_color="white" if T.get(l) else "gray").grid(row=i // 13, column=i % 13, padx=2, pady=2)
    def demo(s):
        ks = list(WORDS) + list("HELOWRDYS"); a = load("sessions", [])
        for dd in range(6, -1, -1):
            for n in range(random.randint(1, 2)):
                st = int((time.time() - dd * 86400 - n * 3600) * 1000); t, ev = 0, []
                for _ in range(random.randint(8, 18)): t += random.randint(2000, 5000); ev.append({"t": t, "k": random.choice(ks), "c": random.randint(70, 99)})
                a.append({"id": st, "start": st, "end": st + t + 3000, "events": ev, "text": text_of(ev)})
        save("sessions", a); save("practice", [{"score": 80}, {"score": 110}, {"score": 134}, {"score": 151}]); s.on_show()
    def wipe(s):
        if messagebox.askyesno("SignSense", "Delete sessions, practice scores and training data?"):
            for n in ("sessions", "practice", "samples", "best"):
                try: os.remove(os.path.join(DATA, n + ".json"))
                except Exception: pass
            s.A.model = Model(); s.on_show()

class Recordings(Page):
    def build(s):
        top = ctk.CTkFrame(s, fg_color="transparent"); top.pack(fill="x")
        ctk.CTkLabel(top, text="Recordings", font=("Segoe UI", 28, "bold")).pack(side="left", padx=10)
        ctk.CTkButton(top, text="Delete all", width=90, command=s.del_all).pack(side="right", padx=4); ctk.CTkButton(top, text="Export all JSON", width=120, command=s.exp_all).pack(side="right", padx=4)
        L = card(s, width=340); L.pack(side="left", fill="y", padx=(0, 10), pady=6); L.pack_propagate(False); title(L, "Saved sessions").pack(anchor="w", padx=14, pady=10)
        s.lst = ctk.CTkScrollableFrame(L, fg_color="transparent"); s.lst.pack(fill="both", expand=True)
        R = card(s); R.pack(side="left", fill="both", expand=True, pady=6); title(R, "Session details").pack(anchor="w", padx=14, pady=10)
        s.tx = ctk.CTkTextbox(R, height=90, font=("Segoe UI", 22, "bold"), wrap="word"); s.tx.pack(fill="x", padx=14)
        r = ctk.CTkFrame(R, fg_color="transparent"); r.pack(fill="x", padx=10, pady=8)
        for t, f in [("🔊 Speak", lambda: speak(s.cur["text"]) if s.cur else None), ("Copy transcript", s.copy), ("Export CSV", s.csv), ("Delete", s.delete)]: ctk.CTkButton(r, text=t, width=110, command=f).pack(side="left", padx=3)
        s.tl = ctk.CTkTextbox(R, font=("Consolas", 13)); s.tl.pack(fill="both", expand=True, padx=14, pady=(0, 14)); s.cur = None
    def on_show(s):
        for w in s.lst.winfo_children(): w.destroy()
        S = load("sessions", [])
        if not S: ctk.CTkLabel(s.lst, text="No recordings yet.\nStart a camera session on Recognize.", text_color="gray").pack(pady=20)
        for x in reversed(S):
            ctk.CTkButton(s.lst, anchor="w", height=48, fg_color=("#F5F7FC", "#242950"), text_color=("black", "white"), hover_color=("#E4E8F3", "#2D3360"),
                text=f"{datetime.fromtimestamp(x['start']/1000).strftime('%d %b %Y, %H:%M')}\n{len(x['events'])} signs · {fmt((x['end']-x['start'])/1000)}", command=lambda x=x: s.show_s(x)).pack(fill="x", pady=3)
    def show_s(s, x):
        s.cur = x; s.tx.delete("1.0", "end"); s.tx.insert("1.0", x.get("text") or "—"); s.tl.delete("1.0", "end")
        s.tl.insert("end", f"{'TIME':<8}{'SIGN':<14}{'CONF'}\n" + "\n".join(f"{fmt(e['t']/1000):<8}{info(e['k'])[1]:<14}{e['c']}%" for e in x["events"]))
    def copy(s):
        if s.cur: s.clipboard_clear(); s.clipboard_append(s.cur["text"])
    def csv(s):
        if not s.cur: return
        f = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="session.csv")
        if f:
            w = csv.writer(open(f, "w", newline="")); w.writerow(["time_s", "sign", "word", "confidence"])
            for e in s.cur["events"]: w.writerow([round(e["t"] / 1000, 1), e["k"], info(e["k"])[1], e["c"]])
    def delete(s):
        if s.cur: save("sessions", [x for x in load("sessions", []) if x["id"] != s.cur["id"]]); s.cur = None; s.tx.delete("1.0", "end"); s.tl.delete("1.0", "end"); s.on_show()
    def del_all(s):
        if messagebox.askyesno("SignSense", "Delete all recordings?"): save("sessions", []); s.on_show()
    def exp_all(s):
        f = filedialog.asksaveasfilename(defaultextension=".json", initialfile="signsense_sessions.json")
        if f: json.dump(load("sessions", []), open(f, "w"), indent=1)

# ---------------- application ----------------
class App(ctk.CTk):
    def __init__(s):
        super().__init__(); s.title("SignSense – Smart Sign Gesture Recognition System"); s.geometry("1360x860"); ctk.set_appearance_mode("light")
        s.model, s.run, s.page, s.writer, s.cap = Model(), False, None, None, None
        side = ctk.CTkFrame(s, width=200, corner_radius=0); side.pack(side="left", fill="y"); side.pack_propagate(False)
        ctk.CTkLabel(side, text="🤟 SignSense", font=("Segoe UI", 22, "bold")).pack(padx=16, pady=20, anchor="w")
        s.body = ctk.CTkFrame(s, fg_color="transparent"); s.body.pack(side="left", fill="both", expand=True, padx=14, pady=14)
        s.pages = {n: c(s) for n, c in [("Home", Home), ("Recognize", Recognize), ("Train", Train), ("Practice", Practice), ("Dashboard", Dashboard), ("Recordings", Recordings)]}
        s.nav = {}
        for n, ic in [("Home","🏠"),("Recognize","📷"),("Train","🔤"),("Practice","🎯"),("Dashboard","📊"),("Recordings","🎞")]:
            b = ctk.CTkButton(side, text=f"{ic}  {n}", anchor="w", fg_color="transparent", text_color=("black", "white"), hover_color=("#E4E8F3", "#2D3360"), command=lambda n=n: s.show(n)); b.pack(fill="x", padx=10, pady=2); s.nav[n] = b
        sw = ctk.CTkSwitch(side, text="Dark mode", command=lambda: ctk.set_appearance_mode("dark" if sw.get() else "light")); sw.pack(side="bottom", padx=16, pady=10)
        s.mirror_v = ctk.CTkSwitch(side, text="Mirror camera"); s.mirror_v.select(); s.mirror_v.pack(side="bottom", padx=16)
        s.cur = None; s.show("Home"); s.protocol("WM_DELETE_WINDOW", s.close)
    def show(s, n):
        if s.cur: s.cur.on_hide(); s.cur.pack_forget()
        s.cur = s.pages[n]; s.cur.pack(fill="both", expand=True); s.cur.on_show()
        for k, b in s.nav.items(): b.configure(fg_color=ACC if k == n else "transparent", text_color="white" if k == n else ("black", "white"))
    def cam_start(s, page):
        s.cap = cv2.VideoCapture(0)
        if not s.cap.isOpened(): messagebox.showerror("SignSense", "Could not open the camera. Close other apps using it and try again."); return False
        s.hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=.6, min_tracking_confidence=.6)
        s.page, s.run = page, True; s.loop(); return True
    def cam_stop(s):
        s.run = False
        if s.cap: s.cap.release()
        if s.writer: s.writer.release(); s.writer = None
        try: s.hands.close()
        except Exception: pass
    def loop(s):
        if not s.run: return
        ok, f = s.cap.read()
        if ok:
            f = cv2.resize(f, (640, 480)); res = s.hands.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); lms = []
            for h in res.multi_hand_landmarks or []:
                lms.append(np.array([[l.x, l.y] for l in h.landmark]))
                mp.solutions.drawing_utils.draw_landmarks(f, h, mp.solutions.hands.HAND_CONNECTIONS, mp.solutions.drawing_utils.DrawingSpec((107, 66, 232), 4, 4), mp.solutions.drawing_utils.DrawingSpec((143, 162, 20), 3))
            if s.writer: s.writer.write(f)
            if s.mirror_v.get(): f = cv2.flip(f, 1)
            img = ctk.CTkImage(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), size=(640, 480))
            s.page.view.configure(image=img, text=""); s.page.view.image = img
            s.page.on_frame(lms)
        s.after(10, s.loop)
    def close(s):
        s.cam_stop(); s.destroy()

if __name__ == "__main__":
    App().mainloop()
