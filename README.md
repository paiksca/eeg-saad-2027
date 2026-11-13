# EEG-sAAD 2027 entry

Entry to the ICASSP 2027 EEG-sAAD Grand Challenge by Samuel Paik-Heintz (Institute for Systems Biology). It runs on Python 3.12 on a CPU.

## Pipeline

1. src/convert.py and src/rangefetch.py read the organizers' preprocessed 32 Hz CND files (1-9 Hz filtfilt and
   downsampling, as released) and keep the 58 channels that the BioSemi and NeuroScan layouts share. For inputs
   without preprocessed files, src/rawprep.py ports the band-pass and downsampling of preprocessCND.m.
2. src/train_final.py trains the model on all five training datasets. The decoder is a CCA with 6 components between
   time-lagged EEG (0 to 13 samples after the envelope sample) and the envelope plus its half-wave rectified
   derivative (0 to 32 samples before it). src/wlearn.py learns the component weights.
   src/nn_dec.py trains 3 small neural encoder pairs on the same data with PyTorch (--fold ALL). The EEG
   encoder reads EEG from 0 to 13 samples after the envelope sample in its first layer, and its later causal,
   dilated layers read only past samples. The envelope encoder reads the envelope and onset feature from 0 to 32
   samples before it. nn_dec.py trains them so that the windowed correlation between their outputs is higher for
   the attended stream than for the unattended one. src/build_nn_model.py appends the encoder outputs to the CCA
   components. It scales each pair's learned weights to an absolute sum of 6 and multiplies them by the --beta
   value (3) divided by the number of pairs (3). src/nnfwd.py runs the encoders in NumPy, and
   inference doesn't need PyTorch.
3. src/model.py runs inference per trial. It applies a common average reference and per-trial z-scoring (both
   exempt from the causality rule), adapts the EEG covariance within the trial from the trial's past EEG (without
   labels), computes an exponentially weighted correlation difference per component (tau 10 s) and holds the
   decisions on the 128 Hz grid.
4. src/make_submission.py writes the CSVs and checks them.

## Reproduce

To reproduce, source src/env.sh and run these commands.

```
python src/train_final.py models/final_onad6_ew10_lda.pkl --K 6 --onset --adapt 0.5 --rule '{"kind": "ew", "tau": 10}' --wkfile logs/wk_onad2.json
python src/nn_dec.py deep8k_all_s0 --fold ALL --arch deep --steps 8000 --seed 0   (saves models/nn_deep8k_all_s0.pt, needs torch 2.15.0)
python src/nn_dec.py deep8k_all_s1 --fold ALL --arch deep --steps 8000 --seed 1   (saves models/nn_deep8k_all_s1.pt, needs torch 2.15.0)
python src/nn_dec.py deep8k_all_s2 --fold ALL --arch deep --steps 8000 --seed 2   (saves models/nn_deep8k_all_s2.pt, needs torch 2.15.0)
python src/build_nn_model.py models/final_onad6_ew10_lda.pkl models/final_onad6_ew10_lda_nn3.pkl --nn models/nn_deep8k_all_s0.pt --nn models/nn_deep8k_all_s1.pt --nn models/nn_deep8k_all_s2.pt --arch deep --beta 3
python src/make_submission.py models/final_onad6_ew10_lda_nn3.pkl out.zip --set nju=<NJU set folder> --set dlaad=<DLAAD set folder> --layout official --code-public true
(each set folder holds dataCND/ with the pre_dataSub, pre_dataStim and dataStim files of the blind test set)
```

src/train_final.py ran with these arguments: {"out": "models/final_onad6_ew10_lda.pkl", "rule": "{\"kind\": \"ew\", \"tau\": 10}", "exclude": "", "K": 6, "lam": 0.1, "lamy": 0.01, "maxlag": 13, "envlag": 32, "onset": true, "wkfile": "logs/wk_onad2.json", "adapt": 0.5, "update": 10.0, "n0": 60.0}

## Lookahead

The lookahead is 1000 ms in total. The CCA and the EEG encoders read EEG up to 406.2 ms after the envelope sample they score,
and the label at time t uses the correlation computed up to t + 593.8 ms. The envelope features and the envelope encoders use past and present
envelope samples. The covariance adaptation for the rows from u onward uses only EEG rows before u. Because the
128 Hz label at sample j takes the 32 Hz decision floor(j / 4), it reads data up to at most j / 128 s + 1 s.
src/check_causal.py and src/check_causal_d.py perturb the inputs after a time point and confirm that no label or
decision changes more than 1 s before it.

## Use of AI assistants

Claude (Anthropic) generated the majority of this code under the author's direction. All AI-generated outputs were
reviewed and revised by the author, who assumes full responsibility for the final work.

## License

MIT (see LICENSE). The challenge data are not included and stay under their owners' terms.
