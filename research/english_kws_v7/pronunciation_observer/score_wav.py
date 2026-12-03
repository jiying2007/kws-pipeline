"""Score a 16 kHz mono utterance using a trained offline pronunciation readout."""
import argparse
import json
from pathlib import Path
from encoder import encode, load_encoder, read_pcm
from readout import load_model, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('encoder_assets',type=Path)
    parser.add_argument('readout_npz',type=Path)
    parser.add_argument('wave',type=Path)
    args = parser.parse_args()
    pcm = read_pcm(args.wave)
    if len(pcm) < 400+6*320:
        result = {'prediction':'OTHER','reason':'insufficient_frames'}
    else:
        net = load_encoder(args.encoder_assets)
        result = predict(load_model(args.readout_npz), encode(net,pcm))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
