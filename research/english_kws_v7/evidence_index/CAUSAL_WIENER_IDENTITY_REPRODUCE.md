# Reproduce fixed waveform prototype
Python 3 and NumPy:
    python test_wiener.py
    python -O test_wiener.py
    python -OO test_wiener.py
enhance(x, 'candidate') accepts finite one-dimensional input PCM in sample units. Completed output prefix is available only at original prefix end +160 input samples. No end padding. Bypass is identity within complete prefix; oracle_psd requires synthetic known noise waveform only for causal PSD calculation, never candidate. No model training or deployment.
Private evidence retains frozen V1298 board IDs, actual filtered PCM, per-window input/posterior SHA and native inference receipts, actual callback replay, paired posterior distance and source metrics. Candidate/raw use the same t+160 nominal algorithmic event clock, never measured wall-clock callback time. Model research batches can include multiple release windows, so throughput/RTF is not device latency. All raw and candidate callback errors counted.
