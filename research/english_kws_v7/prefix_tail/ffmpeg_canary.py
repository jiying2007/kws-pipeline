"""Explicit local 48k->16k non-speech transform canary, not a CI dependency."""
from __future__ import annotations
import argparse,json,subprocess,tempfile,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contract import sha,need
from normalization import PROFILE_SHA,FFMPEG_ID,ARGS,ffmpeg_recompute
from source_packet import prepare_packet
from test_source_packet import packet,replace_fixture_view,makewav,impulses,N,MODE

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ffmpeg",required=True)
    p.add_argument("--binary-sha256",required=True)
    p.add_argument("--version-stdout-sha256",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    trusted={"binary_sha256":a.binary_sha256,"version_stdout_sha256":a.version_stdout_sha256,"profile_sha256":PROFILE_SHA}
    raw=impulses();original=makewav(raw,48000)
    whole,evidence=ffmpeg_recompute(original,input_samples=48000,input_rate=48000,
          window_samples=N,path=a.ffmpeg,trusted_runtime=trusted)
    need(len(whole)==2*N,"CANARY_FULL_LENGTH")
    report={"scope":"non-speech fixture only; not ART or product audio","runtime":trusted,
            "original_wav_sha256":sha(original),"whole_pcm_sha256":sha(whole),
            "whole_samples":len(whole)//2,"chunk_reset_counterexamples":[]}
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"packet";packet(root,"MERO")
        pins=replace_fixture_view(root,"MERO","R0-0-HT",original,whole,FFMPEG_ID,evidence)
        good=prepare_packet(root,candidate="MERO",expected_files_sha256=pins[0],
            expected_plan_sha256=pins[1],mode=MODE,ffmpeg_path=a.ffmpeg,trusted_normalizer=trusted)
        need(good.pcm_by_id["R0-0-HT"]==whole and good.snapshot_info["normalization_evidence"]["R0-0-HT"]["status"]
             =="PINNED_TRANSFORM_RECOMPUTED","CANARY_PACKET_BYTE_BINDING")
        report["correct_packet_verified"]=True
        for chunk in (1024,4097):
            # Deliberately incorrect: independent FFmpeg process per chunk.
            pieces=[raw[i:i+2*chunk] for i in range(0,len(raw),2*chunk)]
            restarted=b"".join(subprocess.run([a.ffmpeg,*ARGS],input=makewav(part,48000),
                         check=True,capture_output=True,timeout=10).stdout for part in pieces)
            candidate=(restarted+bytes(2*N))[:2*N]
            need(candidate!=whole,"CANARY_MUST_FIND_WRONG_PHASE")
            bad_evidence=dict(evidence,normalized_pcm_sha256=sha(candidate))
            pins=replace_fixture_view(root,"MERO","R0-0-HT",original,candidate,FFMPEG_ID,bad_evidence)
            try:
                prepare_packet(root,candidate="MERO",expected_files_sha256=pins[0],expected_plan_sha256=pins[1],
                    mode=MODE,ffmpeg_path=a.ffmpeg,trusted_normalizer=trusted)
            except ValueError as exc:
                need("RECOMPUTED_NORMALIZATION_MISMATCH" in str(exc),"CANARY_UNEXPECTED_REJECTION")
            else:
                raise ValueError("CANARY_WRONG_PHASE_ACCEPTED")
            report["chunk_reset_counterexamples"].append({"input_chunk_samples":chunk,
                "chunk_reset_output_samples":len(restarted)//2,"forced_window_samples":len(candidate)//2,
                "forced_pcm_sha256":sha(candidate),"wrong_phase_rejected":True})
    result=Path(a.output)
    with result.open("x") as f:json.dump(report,f,indent=2);f.write("\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
