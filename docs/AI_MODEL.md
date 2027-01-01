# The optional letter reader

`handtracker studio --ai` reads fingerspelled letters with a trained network. Without `--ai`, the app uses
no AI, as before.

```bash
python -m pip install -e ".[ai]"     # adds MediaPipe
handtracker studio --ai              # the first start downloads MediaPipe's hand model (8 MB)
```

The studio opens with the search scope set to fingerspelling letters. Show one letter, then lower your hand.
When the network is unsure, nothing is added and you pick the letter yourself. In any other scope, and while
you record examples, the app works without AI. Letters read by the network are never saved as examples,
because its measurements can't be compared with outlines.

## What it can't do

- **Ө and Ү are never recognized.** They are not in the training data, and they look like О and Ц to the
  network. Whenever it reads О or Ц, the studio asks you to choose instead of adding a letter.
- **Ъ and Ь come out swapped.** In the mnsl.mn videos the hand turns the opposite way from the Russian
  letters. That is one signer, so the labels were not swapped: the studio asks you to choose here too.
- **Щ and Ш are often confused.** They differ only in a small movement.
- It reads single letters, not words or continuous fingerspelling.
- The scores are not calibrated probabilities.

## Training data

No public dataset of Mongolian Sign Language was found (January 2027). The network was trained on
[Bukva](https://github.com/ai-forever/bukva), clips of the **Russian** manual alphabet: 3,182 clips by 135
signers for training, 680 clips by 20 other signers for testing.
Most handshapes look the same in the Mongolian alphabet on mnsl.mn.

The mnsl.mn videos were not used for training. The 35 letter videos were only used to test the finished
network, and neither they nor anything measured from them is in this repository.

## Results

Each test was run once, after the design was fixed on 22 held-out training signers.

| Test | First guess right | In the top three |
|---|---|---|
| Bukva's test split: 20 signers not in the training data, 680 trimmed clips | 94.0% | 98.5% |
| The same signers, 198 uncut clips through the app's own segmenter | 169 (85%) | 189 (95%) |
| mnsl.mn letter videos: **one signer**, 35 letters | 29 | 32 |

In the last test, 33 of the 35 letters are ones the network knows. It missed И, Щ, Ъ and Ь, and could not
know Ө and Ү. 29 letters scored above the threshold, and 4 of those were wrong: Ө, Ү, Ъ and Ь. The rule that
the studio asks about these letters was added after seeing this, so it is not tested independently.

The uncut clips are six per letter, only files under 7 MB, without the clips that show no letter. They are
the closest to real use. Nobody has tested the reader live with a camera yet, and one
Mongolian signer is too few to state an accuracy for Mongolian signers.

## How it works

MediaPipe finds 21 joints of the raised hand. `letters.features` removes position, size, speed and the
difference between left and right hands, and resamples the movement to 32 moments. Three convolution layers
and one linear layer turn that into a score per letter. The network runs in NumPy, so PyTorch is needed only
for training.

## Train it again

Download and unpack Bukva (27 GB, `trimmed/` and `annotations.tsv` are enough for training, the last
test needs `original/`), then:

```bash
python -m pip install -e ".[ai]" torch
python training/extract.py bukva/trimmed joints
python training/train.py annotations.tsv joints            # results on held-out training signers
python training/train.py annotations.tsv joints --final    # test, and save src/handtracker/letters.npz
python training/extract.py bukva/original uncut-joints
python training/evaluate.py annotations.tsv uncut-joints   # the live-style test, test signers only
```

To add Ө and Ү, record clips of several Mongolian signers with their permission, and add rows for them to
`annotations.tsv`.

## License of the weights

`src/handtracker/letters.npz` is derived from Bukva by Kvanchiani, Surovtsev, Nagaev, Petrova and Kapitanov
([paper](https://arxiv.org/abs/2410.08675)). It is **not** covered by this project's MIT license. It is shared
under Bukva's own [share-alike license](https://github.com/ai-forever/bukva/blob/main/license/en_us.pdf), a
variant of CC BY-SA 4.0, without warranty. Changes made: hand joints were extracted from the videos and a
network was trained on them.
