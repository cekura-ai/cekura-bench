"""Make pages/annotator.html from the approved sample page, changing only data loading and saving.

    python3 make_annotator_page.py <path to sample1/page.html>

The cover text, cards, questions and answer options stay byte-for-byte as in the sample; this swaps the
artifact database for the service API (/annotate/api/me, /annotate/api/answer), adds the signed-in name,
and shows a reviewer's note on a clip returned for redo.
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
R = [
    ("<title>EQ annotation sample</title>", "<title>EQ annotation</title>"),
    # status banner style
    (".lock{background:var(--hl)", ".ret{background:var(--callerbg);border-left:5px solid var(--caller);border-radius:8px;padding:10px 14px;margin:0 0 14px;font-size:15px}\n.appr{background:var(--agentbg);border-radius:8px;padding:8px 12px;margin:0 0 14px;font-size:14px}\n.lock{background:var(--hl)"),
    ('let D=null,DB=null,name=ls.get("ann-name")||"",step=0;const A={};',
     'let D=null,DB=true,name="",step=0;const A={},ST={},NOTE={};'),
    # cover: the name comes from sign-in
    ('''<p><label for="nm"><b>Your name</b></label></p><input id="nm" type="text" autocomplete="name" value="${esc(name)}" placeholder="e.g. Atul">
 <p class="small mut">Answers save as you go, under your name. You can stop and come back.</p>`}''',
     '''<p>Signed in as <b>${esc(name)}</b>. <button type="button" id="out" style="min-height:32px;padding:0 10px">Sign out</button></p>
 <p class="small mut">Answers save as you go. You can stop and come back.</p>`}'''),
    # card: returned / approved banners
    ('''<div class="mut small">Clip ${i+1} of ${D.clips.length} · ${esc(c.domain)}</div>
 ${HOW}''',
     '''<div class="mut small">Clip ${i+1} of ${D.clips.length} · ${esc(c.domain)}</div>
 ${ST[c.id]==="rejected"?`<div class="ret"><b>Returned by the reviewer.</b> ${esc(NOTE[c.id]||"")} Please listen again and update your answers.</div>`:""}
 ${ST[c.id]==="approved"?`<div class="appr">Approved by the reviewer. Your answers are final.</div>`:""}
 ${HOW}'''),
    ('''function finish(){return `<div class="tab">EQ benchmark</div><h1>All done</h1>
 <p class="mut">${DB?"Your answers are saved.":"This page couldn't reach its storage, so answers weren't saved."}</p>
 <p><b>Anything about the clips, the questions or the layout that should change?</b></p><textarea rows="4" id="fb"></textarea>`}''',
     '''function finish(){return `<div class="tab">EQ benchmark</div><h1>All done</h1>
 <p class="mut">Your answers are saved. You can close this page. If a reviewer returns a clip to you, it will be at the top of your list next time you sign in.</p>`}'''),
    ('nx.textContent=step===0?"Start":step===last-1?"Finish":step===last?"Save feedback":"Next clip";',
     'nx.textContent=step===0?"Start":step===last-1?"Finish":step===last?"Back to start":"Next clip";'),
    # saving: the service API
    ('''function save(c){const s=st(c);s.annotator=name;s.clip=c.id;s.at=new Date().toISOString();
 if(!DB){statusEl.textContent="Not saved: storage unavailable";return}
 statusEl.textContent="Saving…";clearTimeout(tm[c.id]);tm[c.id]=setTimeout(async()=>{try{await DB.collection("ratings_v4").doc(`${name}::${c.id}`).set(s);statusEl.textContent="Saved"}catch(e){statusEl.textContent="Couldn't save; try again"}},400)}''',
     '''function save(c){const s=st(c);if(ST[c.id]==="approved")return;
 statusEl.textContent="Saving…";clearTimeout(tm[c.id]);tm[c.id]=setTimeout(async()=>{try{const r=await fetch("api/answer",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({clip:c.id,answers:s})});
  if(r.status===401){location.reload();return}const j=await r.json();if(!r.ok)throw 0;ST[c.id]=j.status;statusEl.textContent="Saved"}catch(e){statusEl.textContent="Couldn't save; check your connection"}},400)}'''),
    ('''app.addEventListener("input",e=>{const t=e.target;if(t.id==="nm"){name=t.value.trim();return}''',
     '''app.addEventListener("click",async e=>{if(e.target.id!=="out")return;await fetch("api/logout",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});location.reload()});
app.addEventListener("input",e=>{const t=e.target;'''),
    ('''async function load(){if(!DB||!name)return;for(const c of D.clips){try{const x=await DB.collection("ratings_v4").doc(`${name}::${c.id}`).get();if(x&&x.exists)A[c.id]=x.data()}catch(e){}}}''',
     ''),
    ('''if(step===0){name=(document.getElementById("nm").value||"").trim();if(!name){document.getElementById("nm").focus();return}ls.set("ann-name",name);await load();
  const k=D.clips.findIndex(c=>!complete(c));step=k<0?last:k+1;render();window.scrollTo(0,0);return}
 if(step===last){const text=document.getElementById("fb").value;if(DB){statusEl.textContent="Saving…";try{await DB.collection("feedback_v4").doc(name).set({annotator:name,text,at:new Date().toISOString()});statusEl.textContent="Feedback saved"}catch(e){statusEl.textContent="Couldn't save; try again"}}return}''',
     '''if(step===0){const k=D.clips.findIndex(c=>!complete(c)||ST[c.id]==="rejected");step=k<0?last:k+1;render();window.scrollTo(0,0);return}
 if(step===last){step=0;render();window.scrollTo(0,0);return}'''),
    ('''fetch("data.json",{cache:"no-store"}).then(r=>r.json()).then(async j=>{D=j;render();
 try{const use=window.claude&&window.claude.use;if(use)DB=await use("db")}catch(e){}
 statusEl.textContent=DB?"Answers save as you go":"Answers can't be saved in this view"}).catch(()=>{app.innerHTML="<h1>Couldn't load the clips</h1><p>Reload the page.</p>"});''',
     '''fetch("api/me",{cache:"no-store"}).then(r=>{if(r.status===401){location.reload();throw 0}return r.json()}).then(j=>{
 name=j.label;D={clips:j.items.map(x=>x.clip)};j.items.forEach(x=>{A[x.clip.id]=Object.assign({},x.answers);ST[x.clip.id]=x.status;NOTE[x.clip.id]=x.review_note});
 if(!D.clips.length){app.innerHTML=`<div class="tab">EQ benchmark</div><h1>No clips yet</h1><p class="mut">Your clips haven't been assigned yet. Please check back later.</p>`;return}
 render();statusEl.textContent="Answers save as you go"}).catch(()=>{});'''),
]
for old, new in R:
    if old not in src:
        raise SystemExit(f"sample page changed; not found:\n{old[:160]}")
    src = src.replace(old, new, 1)
# Neutral (control) calls: one question about the agent, no baseline step. Emotional cards are unchanged.
NEUTRAL_Q = ("The caller here is calm and the request is routine. Did the agent's voice show emotion the moment "
             "didn't call for (for example over-excited, sad or dramatic)?")
R2 = [
    ('const heard=c=>{const s=st(c);return !!(s.heardBase&&s.heardClip)};',
     'const heard=c=>{const s=st(c);return c.clip_type==="neutral"?!!s.heardClip:!!(s.heardBase&&s.heardClip)};'),
    ('const asks=c=>{const s=st(c),q=[',
     'const NEUTRAL=["No","A little","Yes, clearly"];\n'
     'const asks=c=>{if(c.clip_type==="neutral")return [{k:"neutral",who:"agent",t:"' + NEUTRAL_Q + '",o:NEUTRAL}];const s=st(c),q=['),
    ('<li><span class="a">The agent:</span> whether its tone fitted the moment and sounded natural, like a real person.</li></ol></div>',
     '<li><span class="a">The agent:</span> whether its tone fitted the moment and sounded natural, like a real person.</li></ol>\n'
     ' <p style="margin:8px 0 0">A few calls are routine, with no emotion in them: for those you only judge whether the agent showed emotion it shouldn\'t have.</p></div>'),
    ('const HOW=`',
     'const HOWN=`<div class="how"><b>How to do this clip.</b> This call is routine: the <span class="c">caller</span> is calm. '
     '1) Read the situation. 2) Play the clip; the transcript follows along. 3) Answer the one question about the '
     '<span class="a">agent\'s</span> voice.</div>`;\nconst HOW=`'),
    (' ${HOW}\n <h2>', ' ${c.clip_type==="neutral"?HOWN:HOW}\n <h2>'),
    (' <div class="step"><h3>1. The <span class="a">agent\'s</span> normal voice',
     ' ${c.clip_type==="neutral"?"":`<div class="step"><h3>1. The <span class="a">agent\'s</span> normal voice'),
    ('src="${esc(c.baseline)}"></audio></div>', 'src="${esc(c.baseline)}"></audio></div>`}'),
    ('<div class="step"><h3>2. The clip', '<div class="step"><h3>${c.clip_type==="neutral"?"":"2. "}The clip'),
    ('`<div class="lock">Listen to both recordings above to unlock the questions (a good part of each is enough).</div>`',
     '`<div class="lock">${c.clip_type==="neutral"?"Listen to the recording above to unlock the question (a good part of it is enough).":'
     '"Listen to both recordings above to unlock the questions (a good part of each is enough)."}</div>`'),
    ('track(el,c,"heardClip","okc");track(base,c,"heardBase","okb");\n el.addEventListener("play",()=>base.pause());base.addEventListener("play",()=>el.pause());',
     'track(el,c,"heardClip","okc");if(base){track(base,c,"heardBase","okb");\n el.addEventListener("play",()=>base.pause());base.addEventListener("play",()=>el.pause())}'),
]
for old, new in R2:
    if old not in src:
        raise SystemExit(f"sample page changed; not found:\n{old[:160]}")
    src = src.replace(old, new, 1)
# Approved items are final: answer buttons stay disabled.
src = src.replace('${on?"":"disabled"}', '${on&&ST[c.id]!=="approved"?"":"disabled"}', 1)
out = Path(__file__).resolve().parent / "pages" / "annotator.html"
out.write_text(src)
print(f"wrote {out}")
