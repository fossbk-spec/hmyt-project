# REFUGE data access

Use the [official organizer page](https://refuge.grand-challenge.org/REFUGE2018/), its [terms of participation](https://refuge.grand-challenge.org/Rules/) and the [benchmark paper](https://doi.org/10.1016/j.media.2019.101570). Register or request access through the organizer if required. The notebook assumes authorized prepared RGB crops and a matching image manifest. The versioned provenance of the upstream crop generator was not recovered.

The 400 Zeiss training and 400 Canon validation photographs comprise the labelled development corpus. The additional 400 Canon challenge-test photographs do not have usable labels in this coursework analysis. The split is image-level, and grouping by patient or eye has not been verified. Do not redistribute images, masks or row-level exports. Only aggregate results and code are published here.

See datasheet.md and src/verify_authorized_data.py for authorized-development package checks; no raw data or weights distributed.

For the exact M4 archived OOF checksum, five retained checkpoint checksums, source provenance and safe reproduction command, see [artifact manifest](m4_artifact_manifest.json) and [reproducibility response](../report/reproducibility_20261229.md). These do not authenticate the upstream crop generator or medical images.
