# Attribution

## Code and trained parameters

The original HopMask code, trained weights and interface design are released under
the [MIT License](LICENSE). The project was built by EeeEricxiao. The authors of
the speech corpus have not endorsed this project.

## Additional recognition experiment

The [transcription study](https://github.com/EeeEricxiao/hopmask/blob/main/study/transcription.md)
uses [LibriSpeech ASR Corpus, OpenSLR 12](https://www.openslr.org/12),
Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur (2015),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Selected recordings were level matched and mixed with generated noise
or a second reader. Published tables contain identifiers, waveforms'
checksums and scores. Neither the speech files nor transcript text are
included. The [Wav2Vec2 recognizer](https://huggingface.co/facebook/wav2vec2-base-960h)
is a separate download. Its weights are not part of HopMask.

## Speech and environmental recordings

The eight listening pairs embedded in the demo are adaptations of material by
**Cassia Valentini-Botinhao (2017)**, *Noisy speech database for training speech
enhancement algorithms and TTS models, 2016*. University of Edinburgh, School of
Informatics, Centre for Speech Technology Research (CSTR).
[Dataset and persistent identifier](https://doi.org/10.7488/ds/2117) ·
[Catalogue record and rights](https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757/full).

These recordings are provided under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
This separate license applies to the speech examples, including when they are
packaged in an offline HTML file. Retain attribution, the source and license link,
and indicate changes when sharing adaptations.

The five prespecified example pairs p232_216, p257_410, p232_347, p257_095
and p232_378 and the post-hoc error cases p257_376, p257_214 and p232_060 were
resampled from 48 kHz to 16 kHz and quantized to mono PCM16 for listening.
The enhanced and removed signals are computed locally from the noisy channel.
The clean channel is only a reference. The complete training and evaluation
archives are obtained separately from the university.

The corpus credits the [CSTR VCTK corpus](https://doi.org/10.7488/ds/1994)
and environmental sounds from [DEMAND](https://doi.org/10.5281/zenodo.1227121).
