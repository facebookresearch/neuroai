<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralfetch-on-dark.svg">
    <img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralfetch-on-light.svg" alt="neuralfetch" height="80">
  </picture>
</p>

Download backends and data-fetching utilities for neuroimaging datasets.

- **Download backends** for 17 sources: DANDI, DataLad, Dataverse, Donders, Dryad, EEGDash, Figshare, GIN, Globus, Hugging Face, NEMAR, OpenNeuro, OSF, PhysioNet, S3, Synapse and Zenodo
- **BIDS loading and export** through reusable modality bases and an exporter
- **Helper utilities** for study data management and file scanning
- Built on top of [neuralset](https://github.com/facebookresearch/neuroai)

## Install

```bash
pip install neuralfetch
```

## Quickstart

Installing NeuralFetch registers its curated studies in NeuralSet's catalog.
Downloading needs the repositories' clients, which the `quickstart` extra installs:

```bash
pip install 'neuralfetch[quickstart]'
```

```python
import neuralset as ns

# MEG + speech, one subject, from OpenNeuro
study = ns.Study(name="Bel2026PetitListenSample", path="data")
study.download()
events = study.run()
```

## BIDS study bases

Install the optional readers with `pip install 'neuralfetch[bids]'`. Subclass
`bids.BidsEeg`, `bids.BidsFmri`, `bids.BidsFnirs`, `bids.BidsIeeg`, or `bids.BidsMeg`
to define a named study. They are reusable bases, not datasets in `Study.catalog()`.

```python
from neuralfetch import bids

class MyEegStudy(bids.BidsEeg):
    def _download(self, overwrite: bool = False) -> None:
        raise NotImplementedError("Place the BIDS dataset in MyEegStudy/download")
```

The bases discover recordings and parse BIDS events and metadata. Override
`_bids_root()` for a non-standard layout or `_load_timeline_events()` for
study-specific events. M/EEG reads apply channel types, montage and bad-channel
metadata through `mne-bids`. fMRI resolves TR from BIDS sidecars unless the
study sets `TR`; raw BOLD uses `space="custom"`, with derivatives attached by
`Study` automatically.

Downloading is separate from loading. For OpenNeuro, install neuralfetch and
compose `neuralfetch.download.OpenneuroMixin` on the left of the
modality base, then set the accession in `dataset_name`.

## Download permissions

Downloads made through `download_file`, including Zenodo files, honor inherited
creation permissions on POSIX systems after the transfer and any requested
checksum verification succeed. For group-readable/writable files and directories:

```bash
umask 002
neuralfetch download MyStudy
```

The file mode follows the process umask and destination directory policy, as for
normal file creation: `002` gives `664`, `007` gives `660`, and `077` gives `600`
when no default ACL changes the result. Directories and extracted zip members
retain their normal creation behavior. Incomplete download payloads remain
private until verification; cache hits and failed transfers do not change
existing files. Correcting permissions of previously downloaded files is a
separate operation.

The implementation uses an empty, randomly named sibling permission probe; it
does not read/change the process umask or copy the downloaded payload. Permission
failures are raised before a success marker is written; the verified file is
left private and any later permission correction is a separate operation.
Platforms without POSIX permission support retain Pooch's behavior. This policy does not apply to
backends using other clients, such as S3 or NEMAR.

## Documentation

[facebookresearch.github.io/neuroai/neuralfetch](https://facebookresearch.github.io/neuroai/neuralfetch/index.html):
installation, tutorials, the sample datasets, the study explorer and the API reference.

## Citation

```bibtex
@article{king2026neuralset,
  title  = {NeuralSet: A High-Performing Python Package for Neuro-AI},
  author = {King, Jean-R{\'e}mi and Bel, Corentin and Evanson, Linnea
            and Gadonneix, Julien and Houhamdi, Sophia and L{\'e}vy, Jarod
            and Raugel, Josephine and Santos Revilla, Andrea
            and Zhang, Mingfang and Bonnaire, Julie and Caucheteux, Charlotte
            and D{\'e}fossez, Alexandre and Desbordes, Th{\'e}o
            and Diego-Sim{\'o}n, Pablo and Khanna, Shubh and Millet, Juliette
            and Orhan, Pierre and Panchavati, Saarang and Ratouchniak, Antoine
            and Thual, Alexis and Brooks, Teon L. and Begany, Katelyn
            and Benchetrit, Yohann and Careil, Marl{\`e}ne and Banville, Hubert
            and d'Ascoli, St{\'e}phane and Dahan, Simon and Rapin, J{\'e}r{\'e}my},
  year   = {2026},
  journal = {arXiv preprint arXiv:2605.03169},
  url    = {https://arxiv.org/abs/2605.03169},
}
```

## Third-party content

References to third-party content from other locations are subject to
their own licenses and you may have other legal obligations or
restrictions that govern your use of that content.

## License

This project is licensed under the MIT License. See [LICENSE](https://github.com/facebookresearch/neuroai/blob/main/neuralfetch-repo/LICENSE) for details.
