# Sentiment Analysis of Podcast Conversations

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?logo=tensorflow&logoColor=white)
![Whisper](https://img.shields.io/badge/OpenAI-Whisper-412991)

An end-to-end NLP pipeline that collects podcast audio from YouTube, transcribes it, labels each sentence as **positive**, **neutral** or **negative**, and trains classifiers to predict that sentiment. A final demo takes any audio or video file and returns a per-speaker and overall sentiment summary.

---

## Pipeline

```
YouTube search ──► Audio download ──► Transcription ──► Sentiment labelling ──► Cleaning ──► Model training ──► Demo
 (YouTube API)       (yt-dlp, MP3)    (AssemblyAI,        (VADER / TextBlob)     (NLTK)      (NB, LR, RF,      (Whisper +
                                       speaker labels)                                         LSTM)            saved model)
```

| Notebook | What it does |
|---|---|
| [`01_data_collection_and_labelling.ipynb`](notebooks/01_data_collection_and_labelling.ipynb) | Searches YouTube for podcast episodes, downloads 10 as MP3, transcribes them with speaker labels, scores each utterance with VADER and combines everything into one dataset. |
| [`02_model_training.ipynb`](notebooks/02_model_training.ipynb) | Cleans the text (lowercasing, stop-word removal, lemmatisation), labels sentiment with TextBlob polarity, vectorises the text and trains and evaluates four models. |
| [`03_podcast_sentiment_demo.ipynb`](notebooks/03_podcast_sentiment_demo.ipynb) | Takes an uploaded audio or video file, transcribes it with Whisper, splits it into two speakers and uses the trained Logistic Regression model to report the sentiment of each speaker and of the whole conversation. |

---

## Results

The dataset has about 4,700 transcribed utterances, split 80/20 into training and test sets (938 test samples). The text is represented as bag-of-words counts, using the 5,000 most frequent words.

| Model | Accuracy | Macro F1 |
|---|:---:|:---:|
| **Logistic Regression** | **0.874** | **0.86** |
| Random Forest (100 trees) | 0.840 | 0.81 |
| Multinomial Naive Bayes | 0.671 | 0.65 |
| LSTM (128 units) | 0.587 | 0.25 |

- **Logistic Regression** performed best. It is especially strong on neutral sentences, with 0.98 recall.
- The **LSTM** collapsed to predicting a single class. On a dataset this small, the simpler linear models clearly win. Pretrained embeddings or a transformer such as DistilBERT would be the natural next step.

<p align="center">
  <img src="images/sentiment_distribution.png" width="45%" alt="Sentiment distribution">
  <img src="images/confusion_matrix_logistic_regression.png" width="42%" alt="Logistic Regression confusion matrix">
</p>
<p align="center"><sub>Label encoding: 0 = negative, 1 = neutral, 2 = positive</sub></p>

---

## Data

Intermediate outputs from each stage are included in [`data/`](data):

| File | Contents |
|---|---|
| `01_transcripts.zip` | Raw transcripts, one CSV per episode, with speaker labels |
| `02_sentiment_scores.zip` | Transcripts with VADER sentiment scores |
| `03_preprocessed.zip` | Cleaned, per-episode sentiment files |
| `04_combined_dataset.zip` | `combined_sentiments.csv`, the final dataset used for training |

To skip data collection, unzip `04_combined_dataset.zip` and start from notebook 02. Notebook 02 saves the vectoriser, label encoder and models, and notebook 03 loads them to run the demo.

---

## Getting started

The notebooks were developed in **Google Colab**. Running them locally also works if you update the file paths.

```bash
git clone https://github.com/KentKevinTDL/Sentimental-Analysis-of-Conversations.git
cd Sentimental-Analysis-of-Conversations
pip install -r requirements.txt
```

Notebook 01 calls two external APIs. Set your own keys as environment variables before running it:

```bash
export YOUTUBE_API_KEY="your-youtube-data-api-key"
export ASSEMBLYAI_API_KEY="your-assemblyai-key"
```

Audio download and conversion also require `ffmpeg` to be installed.

---

## Tech stack

Python · pandas · NLTK (VADER) · TextBlob · scikit-learn · TensorFlow/Keras · OpenAI Whisper · AssemblyAI · yt-dlp · MoviePy · Matplotlib · seaborn

---

## Limitations and future work

- **The labels are automatic, not human-annotated.** TextBlob polarity produced them, so the models are learning to approximate TextBlob. A manually labelled sample would give a truer measure of accuracy.
- **Speaker separation in the demo is basic.** It alternates between segments rather than recognising voices. Using real speaker diarisation (for example, pyannote) would make the per-speaker results meaningful.
- Possible next steps: fine-tune a transformer model, and package the demo as a small web app.
