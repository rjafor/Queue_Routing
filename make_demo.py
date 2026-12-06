"""Create an offline interactive replay and silent 70-second MP4 from measured logs.
The first 40 consecutive decisions (high load, held-out trace 3000, seed 11)
are shown. No extra training or hand-coded action decisions are used.
"""
from pathlib import Path
import json, subprocess, shutil, tempfile
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; DEMO=ROOT/'demo';DEMO.mkdir(exist_ok=True)
METHODS=['Shortest time','Q-learning','Double DQN']; COLORS=['#64748b','#0284c7','#0f766e']
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

def font(size,bold=False):
    try:return ImageFont.truetype(BOLD if bold else FONT,size)
    except OSError:return ImageFont.load_default(size=size)

def frame(rows,slot,final=False):
    im=Image.new('RGB',(1280,720),'#f7f9fc');d=ImageDraw.Draw(im)
    d.rectangle((0,0,1280,102),fill='#12253b')
    d.text((40,22),'QUEUE ROUTING  /  HELD-OUT DEMONSTRATION',font=font(19,True),fill='#6ee7d7')
    d.text((40,49),'Same jobs, different routing decisions',font=font(29,True),fill='white')
    if final:
        d.text((42,132),'First 40 slots completed',font=font(28,True),fill='#12253b')
        d.text((42,175),'Final outcomes for this single 1,000-slot trace (not the five-seed average).',font=font(19),fill='#475569')
        for i,(m,c) in enumerate(zip(METHODS,COLORS)):
            g=rows[m];a=g[g.job!=0];r=(a.action==2).sum();y=224+i*125
            d.rounded_rectangle((40,y,1240,y+105),radius=12,fill='white',outline='#cbd5e1',width=2)
            d.rectangle((40,y,49,y+105),fill=c)
            d.text((68,y+22),m,font=font(25,True),fill=c)
            d.text((390,y+20),f'{g.reward.sum()/len(a):.3f}',font=font(27,True),fill='#12253b');d.text((390,y+58),'Reward / arrival',font=font(17),fill='#475569')
            d.text((690,y+20),f'{100*r/len(a):.1f}%',font=font(27,True),fill='#12253b');d.text((690,y+58),'Rejected arrivals',font=font(17),fill='#475569')
            d.text((965,y+20),f'{a[a.latency>0].latency.mean():.2f}',font=font(27,True),fill='#12253b');d.text((965,y+58),'Mean latency (slots)',font=font(17),fill='#475569')
        d.text((42,676),'Source: demo_trace.csv | Frozen seed 11 policies | No learning during evaluation',font=font(15),fill='#475569')
        return im
    j=int(rows[METHODS[0]].iloc[slot].job);job=['No arrival','Small job','Large job'][j]
    d.text((40,119),f'SLOT {slot+1:02d} / 40   •   Incoming: {job}',font=font(26,True),fill='#12253b')
    d.text((40,157),'Queues show remaining service work before the action (capacity: 12 slots).',font=font(18),fill='#475569')
    for i,(m,c) in enumerate(zip(METHODS,COLORS)):
        r=rows[m].iloc[slot];y=195+i*151
        d.rounded_rectangle((40,y,1240,y+137),radius=12,fill='white',outline='#cbd5e1',width=2)
        d.rectangle((40,y,49,y+137),fill=c)
        d.text((65,y+16),m,font=font(23,True),fill=c)
        a=int(r.action);label=('No-op' if j==0 else ['CPU','Accelerator','Reject'][a]);d.text((65,y+51),f'Action: {label}',font=font(19,True),fill='#be123c' if label=='Reject' else '#12253b')
        d.text((65,y+84),f'Reward: {r.reward:+.1f}',font=font(19),fill='#475569')
        for k,(name,val,nxt,xx) in enumerate([('CPU',int(r.cpu),int(r.next_cpu),345),('Accelerator',int(r.accelerator),int(r.next_accelerator),655)]):
            d.text((xx,y+14),f'{name}: {val} → {nxt}',font=font(19,True),fill='#12253b')
            for q in range(12):
                x=xx+q*19;d.rounded_rectangle((x,y+47,x+15,y+77),radius=2,fill=c if q<val else '#e2e8f0')
            d.text((xx,y+91),'Remaining work',font=font(15),fill='#64748b')
        d.text((955,y+14),'Cumulative reward',font=font(17),fill='#475569');d.text((955,y+47),f'{r.cumulative_reward:.1f}',font=font(31,True),fill='#12253b')
        d.text((955,y+91),f'Latency: {int(r.latency)}' if r.latency else 'No accepted job',font=font(16),fill='#475569')
    d.text((40,672),'High load: p = 0.90 | Held-out trace 3000 | RL seed 11 | Actual logged decisions',font=font(15),fill='#475569')
    return im

def main():
    df=pd.read_csv(OUT/'demo_trace.csv');rows={m:df[df.method==m].reset_index(drop=True) for m in METHODS}
    frame(rows,0).save(DEMO/'demo_preview.png');frame(rows,0,True).save(DEMO/'demo_summary.png')
    data={m:g[['slot','cpu','accelerator','job','action','reward','cumulative_reward','latency','next_cpu','next_accelerator']].to_dict('records') for m,g in rows.items()}
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Queue-aware routing | Replay</title><style>body{font:16px system-ui;margin:0;background:#f1f5f9;color:#12253b}header{padding:24px 5%;background:#12253b;color:white}main{max-width:1200px;margin:auto;padding:22px}.controls,.row{background:white;padding:18px;border-radius:12px;margin:12px 0;border:1px solid #cbd5e1}button,select{font:inherit;padding:9px;margin:4px}input{width:60%}.row{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:14px}.bar{display:flex;gap:3px}.bar span{display:block;width:14px;height:22px;background:#e2e8f0;border-radius:2px}h2,h3{margin:5px 0 10px}small{color:#526477}@media(max-width:850px){.row{grid-template-columns:1fr 1fr}}</style><header><h1>Queue-aware job routing</h1><p>Frozen policies • high load • held-out trace 3000 • training seed 11</p></header><main><div class="controls"><button id="play">Play</button><button id="back">Previous</button><button id="next">Next</button><button id="reset">Reset</button><label>Speed <select id="speed"><option value="1000">1 slot/s</option><option value="250">4 slots/s</option><option value="100">10 slots/s</option></select></label><br><input id="slider" type="range" min="0" max="999" value="0"><strong id="slot"></strong><h2 id="job"></h2><small>Bars represent remaining work before routing; arrows show remaining work after the slot. Same arrivals across all methods.</small></div><div id="rows"></div><p>Replay of measured simulation outputs, not a physical cluster. Each policy runs independently on the same arrival trace.</p></main><script>const data=DATA;const methods=Object.keys(data),colors=['#64748b','#0284c7','#0f766e'];let i=0,timer=null;const $=id=>document.getElementById(id);function bar(n,c){return '<div class="bar">'+Array.from({length:12},(_,j)=>'<span style="background:'+(j<n?c:'#e2e8f0')+'"></span>').join('')+'</div>'}function draw(){i=Math.max(0,Math.min(999,i));$('slider').value=i;$('slot').textContent=' Slot '+(i+1)+' / 1000';$('job').textContent='Incoming: '+['No arrival','Small job','Large job'][data[methods[0]][i].job];$('rows').innerHTML=methods.map((m,k)=>{let r=data[m][i],act=r.job===0?'No-op':['CPU','Accelerator','Reject'][r.action];return `<div class="row" style="border-left:8px solid ${colors[k]}"><div><h3>${m}</h3><b>Action: ${act}</b><p>Reward: ${r.reward.toFixed(1)}</p></div><div><b>CPU ${r.cpu} → ${r.next_cpu}</b>${bar(r.cpu,colors[k])}</div><div><b>Accelerator ${r.accelerator} → ${r.next_accelerator}</b>${bar(r.accelerator,colors[k])}</div><div><b>Cumulative reward: ${r.cumulative_reward.toFixed(1)}</b><p>Accepted latency: ${r.latency||'—'}</p></div></div>`}).join('')};function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}function play(){timer=setInterval(()=>{if(i>=999)stop();else{i++;draw()}},+$('speed').value);$('play').textContent='Pause'}$('play').onclick=()=>timer?stop():play();$('speed').onchange=()=>{if(timer){stop();play()}};$('next').onclick=()=>{i++;draw()};$('back').onclick=()=>{i--;draw()};$('reset').onclick=()=>{stop();i=0;draw()};$('slider').oninput=e=>{i=+e.target.value;draw()};draw();</script></html>'''
    (DEMO/'interactive_replay.html').write_text(html.replace('DATA',json.dumps(data)),encoding='utf8')
    if not shutil.which('ffmpeg'):
        print('ffmpeg not found; HTML and still previews created');return
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(40):frame(rows,i).save(Path(tmp)/f'{i:03d}.png')
        # 40 consecutive slots at 1.5 s per slot, plus a 10 s results screen.
        for i in range(40,47):frame(rows,0,True).save(Path(tmp)/f'{i:03d}.png')
        subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','2/3','-i',str(Path(tmp)/'%03d.png'),'-c:v','libx264','-pix_fmt','yuv420p','-vf','fps=24','-t','70','-movflags','+faststart',str(DEMO/'queue_routing_demo.mp4')],check=True)
    print('Created 70-second MP4 and offline replay')
if __name__=='__main__':main()
