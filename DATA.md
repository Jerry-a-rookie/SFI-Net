# Data preparation

Place config.json beside X.npy, y.npy, subject_ids.npy and splits.json. Use a common channel order and sample rate. Resample and segment before exporting. An example split for six pseudonymous subjects is

```json
{"train":[10,11],"val":[12,13],"test":[14,15]}
```

IDs must match the array exactly. Choose splits with every class represented. Multiple windows from a person share one ID. Supply numeric arrays without pickle. For pre-normalized data set normalization to "none" and ensure preprocessing has not used validation or test samples. The private example inherits optimization defaults from configs/PTB.json with the overrides shown in examples/hospital.json.

## Benchmark inputs

Obtain data via [Medformer](https://github.com/DL4mHealth/Medformer). Dataset access and split choice are separate. Inspect the actual split before comparing with a paper.

* For APAVA, ADFTD and PTB the server loader accepts a root containing APAVA/, ADFD/ or PTB/ respectively. Inside each use Feature/feature_ID.npy and Label/label.npy with rows [class, subject ID]. APAVA uses validation IDs 15, 16, 19 and 20 and test IDs 1, 2, 17 and 18. ADFTD and PTB preserve class-wise label row order.
* For any independent protocol, provide preprocessed X.npy, y.npy, subject_ids.npy and splits.json directly under --data. Export windows as [samples,time,channels], match each class and subject ID to its window, and preserve the study split. The benchmark route expects preprocessing to be complete. PTB-XL and HAR require prepared arrays or the server bundle format. A raw download is not a complete split specification.
* Server bundles use windows_float32.npy, labels.npy, subject_ids.npy and splits.csv with subject_id and split columns. See sfinet/data.py.
* ADFTD-dependent alone expects three lists of zero-based window indices in splits.json and deliberately permits the same subject across sets. Never use this mode to estimate generalization to unseen patients.

Use --check before training. The local outputs contain model weights and may include sensitive derived information. Keep them under the same access controls as the study.
