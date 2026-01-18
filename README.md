# Buki-Macedonian-ASR

Automatic Speech Recognition (ASR) models for the Macedonian language, developed using the [SpeechBrain](https://speechbrain.github.io/) toolkit.

## Models

Two pre-trained models are available on Hugging Face:

| Model | Architecture | Hugging Face Link |
|-------|-------------|-------------------|
| Buki-Wav2Vec2 | Wav2Vec2 | [Macedonian-ASR/buki-wav2vec2-2.0](https://huggingface.co/Macedonian-ASR/buki-wav2vec2-2.0) |
| Buki-Whisper | Whisper | [Macedonian-ASR/buki-whisper-2.0](https://huggingface.co/Macedonian-ASR/buki-whisper-2.0) |

## Installation

```bash
pip install -r requirements.txt
```

## Training

To train the models, navigate to the appropriate model directory and run:

```bash
python train.py hyperparams.yaml
```

## Inference

### Using the Whisper Model

```python
import torch
from speechbrain.inference.interfaces import foreign_class

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
asr_classifier = foreign_class(
    source="Macedonian-ASR/buki-whisper-2.0",
    pymodule_file="custom_interface.py",
    classname="ASR"
)
asr_classifier = asr_classifier.to(device)
predictions = asr_classifier.classify_file("audio_file.wav", device)
print(predictions)
```

### Using the Wav2Vec2 Model

```python
import torch
from speechbrain.inference.interfaces import foreign_class

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
asr_classifier = foreign_class(
    source="Macedonian-ASR/buki-wav2vec2-2.0",
    pymodule_file="custom_interface.py",
    classname="ASR"
)
asr_classifier = asr_classifier.to(device)
predictions = asr_classifier.classify_file("audio_file.wav", device)
print(predictions)
```

## Web UI

A Gradio-based web interface is available in the `web_ui/` directory:

```bash
cd web_ui
python app.py
```

This provides:
- Microphone transcription
- File upload transcription
- Automatic punctuation and capitalization restoration

## Project Structure

```
.
├── models/
│   ├── buki-wav2vec2/      # Wav2Vec2 model training code
│   │   ├── train.py
│   │   └── custom_interface_app.py
│   └── buki-whisper/       # Whisper model training code
│       ├── train.py
│       └── custom_interface_app.py
├── web_ui/
│   └── app.py              # Gradio web interface
├── requirements.txt
└── README.md
```

## Citation

If you use this work, please cite:

```bibtex
@misc{buki-macedonian-asr,
  title={Buki: Macedonian Automatic Speech Recognition},
  author={Porjazovski, Dejan and Jakimovska, Ilina and Čukaliev, Ordan and Stikov, Nikola},
  year={2024},
  publisher={Hugging Face},
  url={https://huggingface.co/Macedonian-ASR}
}
```

## Acknowledgments

This collaboration is part of the activities of the [KANTAROT Foundation](https://qantarot.substack.com/about) and the [Center for Advanced Interdisciplinary Research (CeNIIs)](https://ukim.edu.mk/en/centri/centar-za-napredni-interdisciplinarni-istrazhuvanja-ceniis) at UKIM.

Training data includes contributions from:
- Digital Archive for Ethnological and Anthropological Resources (DAEAR)
- EtnoAnthropoZum audio journal
- "Obični luǵe" podcast
- "Nauka za deca" video series
- Mozilla Common Voice (Macedonian, v19.0)
- And many individual contributors

## License

See [LICENSE](LICENSE) for details.
