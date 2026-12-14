"""Local-only development listening sheet. Never changes labels or training inputs."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import wave

if __package__:
    from .pcr02_r1_paths import reviewed
else:
    from pcr02_r1_paths import reviewed

CASES = (
    ("development64", 0, 2, "accepted", "636705536d4d78fc892cc7bbfae3dca227b26d494157b3c480d63268c5cd8631"),
    ("development64", 3, 1, "accepted", "d3c7fa79aaeb273a93379637cdf1d93b8ce4f5af7d7983bdf974dfd966b94fa4"),
    ("development64", 9, 1, "accepted", "614df5de255d0609ef1894f1ed085d4a5c32100ce3919dee6320e4ba5d7f20e8"),
    ("development64", 24, 1, "rejected", "dac5ae140b57cf72b15471f8046cae0aea31a6e1531cc97a0aa2559993aca5c2"),
    ("development64", 44, 2, "rejected", "aaf9c6e257d9e96513a45a9c0f50c611aed03624f2bd13008ccb8f26166ac221"),
    ("train", 9, 2, "accepted", "6ceda4e0018711f493b70008f1cd17797f4a528f3e3a7a1997fe229454af8b07"),
    ("cosy", 3, 1, "rejected", "c9e805ff11802d8a58a56a507bac7d15ca662274ee592a6cc3e1d67b9df865c0"),
    ("cosy", 4, 2, "accepted", "1a7bd011f027494552d7cd1aab64e4b124f4d315bacb6695722277c2473fcb4a"),
    ("development64", 2, 0, "accepted", "423b2c1b9502a6a877fba41e24f18b8e965e2db0ac78c8a9a8832d601d5743bc"),
    ("train", 3, 0, "accepted", "2cd7290a6a348079b06df6f368b3b457d44ba8d239d8958f0d1f03b9e192914c"),
    ("near-words", 1, 0, "accepted", "9fd473ac1762964b60d6e51cc57f543206fc5058f7673f94ecfc017273b0ed78"),
    ("near-words", 5, 0, "accepted", "57d7bc3b9f975a53ae41ac9b3c39a24ab5f276410992bd503dfbf01af6101108"),
)
CHOICES = ("你好小窝", "小窝小窝", "近音或其他称呼", "发音不完整", "其他内容", "听不清或无法区分")
VERSION = "pcr02-listen-v1"


def collect(rows):
    selected = {}
    expected = {(g, i): (w, v, h) for g, i, w, v, h in CASES}
    for group, index, label, pcm, review in rows:
        key = group, index
        if key not in expected:
            continue
        digest = sha256(pcm).hexdigest()
        if (label, review, digest) != expected[key] or digest in selected:
            raise ValueError("Changed or duplicate listening clip")
        selected[digest] = pcm
    if len(selected) != len(CASES):
        raise ValueError("Missing listening clips")
    return selected


def wav64(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(pcm)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def render(clips):
    items = [[key, wav64(clips[key])] for key in sorted(clips)]
    return PAGE.replace("@ITEMS@", json.dumps(items)).replace(
        "@CHOICES@", json.dumps(CHOICES, ensure_ascii=False)).replace("@VERSION@", VERSION)


def summarize(ballot):
    if (not isinstance(ballot, dict) or set(ballot) != {"version", "answers"}
            or ballot["version"] != VERSION or not isinstance(ballot["answers"], dict)):
        raise ValueError("Unexpected review format")
    answers = ballot["answers"]
    if set(answers) != {row[-1] for row in CASES} or any(v not in CHOICES for v in answers.values()):
        raise ValueError("Missing, unknown or invalid answer")
    return [dict(group=g, index=i, original_label=w, machine=v, heard=answers[h])
            for g, i, w, v, h in CASES]


def unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate review field")
    return data


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>中文语音盲听</title>
<style>
body{margin:0;background:#f1f5f5;color:#142e36;font:16px/1.65 system-ui,sans-serif}
main{max-width:640px;margin:5vh auto;padding:24px}section{background:white;border:1px solid #dae5e6;border-radius:18px;padding:24px}
header,footer{display:flex;align-items:center;justify-content:space-between;gap:10px}
small,output{color:#11675b;font-weight:650}h1{font-size:28px;margin:12px 0 0}p{color:#405c63}
audio,progress{width:100%;accent-color:#147662}progress{height:8px;margin:10px 0 22px}
button{font:inherit;color:inherit;border:1px solid #b7ccce;background:white;border-radius:10px;padding:10px;cursor:pointer}
button:disabled{opacity:.48;cursor:default}button[aria-pressed=true],#save{background:#11675b;color:white}
#options{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;margin:20px 0}
footer{margin-top:20px;flex-wrap:wrap}#tip{font-size:14px}button:focus-visible{outline:3px solid #cf812b}
</style>
<main><small>PCR02　/　离线研究</small><h1>你听到了什么？</h1>
<p>请听完整段语音，再按实际听感选择。可以重播。口音或同音字难以区分时，请保留不确定性。</p>
<section><header><strong id="pos"></strong><output id="done"></output></header>
<progress id="bar" value="0"></progress>
<audio controls preload="auto" id="player" aria-label="当前录音"></audio>
<div id="options"></div><div id="tip" role="status"></div></section>
<footer><button id="prev">上一条</button><button id="next">下一条</button><button id="save" disabled>导出听审结果</button></footer>
<p>仅在本页处理。关闭或刷新前请导出，导出文件不含录音和个人信息。请勿外传研究素材。</p></main>
<script>
const clips=@ITEMS@, choices=@CHOICES@;
const get=id=>document.getElementById(id), player=get("player"), answers={}, played=new Set();
let at=0;
for(let i=clips.length-1;i>0;i--){
 const j=Math.floor(Math.random()*(i+1)); [clips[i],clips[j]]=[clips[j],clips[i]];
}
const buttons=choices.map(value=>{
 const b=document.createElement("button");b.textContent=value;
 b.onclick=()=>{answers[clips[at][0]]=value;refresh()};
 get("options").appendChild(b);return b;
});
function refresh(){
 const key=clips[at][0], count=Object.keys(answers).length;
 get("done").textContent="已评 "+count+" / "+clips.length;
 get("bar").max=clips.length;get("bar").value=count;
 buttons.forEach(b=>{b.disabled=!played.has(key);b.setAttribute("aria-pressed",String(answers[key]===b.textContent))});
 get("prev").disabled=at===0;get("next").disabled=at===clips.length-1||!answers[key];
 get("save").disabled=count!==clips.length;
 get("tip").textContent=!played.has(key)?"播放结束后可选择。":count===clips.length?"已全部完成，可导出结果。":answers[key]?"已记录，可继续下一条。":"请选择最接近的听感。";
}
function show(){
 player.pause();player.src="data:audio/wav;base64,"+clips[at][1];
 get("pos").textContent="录音 "+(at+1)+" / "+clips.length;refresh();
}
player.onended=()=>{if(player.ended){played.add(clips[at][0]);refresh()}};
player.onerror=()=>{get("tip").textContent="音频加载失败，请检查文件是否完整。"};
get("prev").onclick=()=>{at--;show()};get("next").onclick=()=>{at++;show()};
get("save").onclick=()=>{
 const a=document.createElement("a");
 a.href="data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify({version:"@VERSION@",answers}));
 a.download="pcr02-listen.json";document.body.appendChild(a);a.click();a.remove();
};
show();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path)
    action.add_argument("--answers", type=Path)
    args = parser.parse_args()
    clips = collect(reviewed(args.root))
    report = dict(version=VERSION, count=len(clips))
    if args.answers:
        report["review"] = summarize(json.loads(args.answers.read_text(encoding="utf-8"),
                                               object_pairs_hook=unique))
    else:
        page = render(clips).encode("utf-8")
        report["html_sha256"] = sha256(page).hexdigest()
        if not args.dry_run:
            if args.output is None:
                parser.error("Supply --output or use --dry-run")
            with args.output.open("xb") as out:
                out.write(page)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
