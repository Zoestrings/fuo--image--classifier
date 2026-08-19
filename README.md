# FUO Otuoke — Image Classification Portal

A full-stack web application for Federal University Otuoke that trains a
scikit-learn `RandomForestClassifier` on image data and serves it through a
Flask API and a plain, professional browser interface: upload an image,
get a classification result with a reference number.

Runs out of the box on a demo dataset (scikit-learn's 1,797-image `digits`
set), and also accepts your own image folders for real classification tasks.

## 1. Architecture

```
Browser (index.html/css/js)
     │  fetch()
     ▼
Flask API (app.py) ── serves the site + REST endpoints
     │
     ├── train_model.py  ── feature extraction (HOG or raw pixels) + RF training
     ├── model/           ── rf_model.joblib, metadata.json (persisted model)
     ├── database.py      ── SQLite: classification results log
     └── db/canopy.db
```

The public site only ever shows an upload form and a plain result
(class, confidence, reference number, timestamp) — no model internals,
tuning controls, or ensemble mechanics are exposed to visitors.

**Why Random Forest for images, and not a CNN?** RF has no built-in
spatial/convolutional prior, so raw pixels are a weak input for anything
beyond tiny, centered images (which is why the demo uses 8x8 digits
directly). For general photos, the pipeline extracts **HOG (Histogram of
Oriented Gradients)** features first — a classical computer-vision
descriptor that encodes local edge orientation — and the forest classifies
on those. This keeps training fast, interpretable, and cheap on CPU-only
infrastructure, which matters at big-data scale (Section 4).

## 2. Running it

```bash
pip install -r requirements.txt
python train_model.py              # trains the demo model (~1s, 96%+ accuracy)
python app.py                      # starts the site on http://localhost:5000
```

To train on your own images instead:

```bash
# data/my_set/cats/*.jpg, data/my_set/dogs/*.jpg, ...
python train_model.py --data-dir data/my_set --n-estimators 300
```

## 3. API
 
| Endpoint | Method | Purpose |
|---|---|---|
| `/api/classify` | POST (`image` file) | Classify one image; returns reference number, class, confidence, latency, timestamp |
| `/api/classify/batch` | POST (`images` files) | High-throughput batch classification for multiple images with vector inference |
| `/api/train/incremental` | POST (JSON `{"add_trees": N}`) | Online expansion of the Random Forest ensemble without retraining from scratch |
| `/api/model/info` | GET | Model metadata, tree count, feature dimensions, and big data scaling profile |
| `/api/history` | GET | Recent classification results from the SQLite log |
| `/api/health` | GET | Liveness check with ensemble status |

## 4. Scaling this to a real big-data environment

This repo is a correct, runnable reference implementation at demo scale
(thousands of images, single machine). Here is the concrete path from here
to a production system handling millions of images — this is the "design"
half of the brief, kept honest rather than simulated:

**Storage & ingestion.** Replace local folders with object storage (S3 /
HDFS / GCS). Land raw images there; a message queue (Kafka/SQS) tracks new
arrivals so training and inference pipelines can consume them as a stream
rather than a fixed batch.

**Distributed training.** scikit-learn is single-machine and holds all
features in memory, which caps it around low-millions of samples on one
box. Two proven ways past that ceiling, keeping the same Random Forest
approach:
- **Spark MLlib's `RandomForestClassifier`** — trains across a cluster by
  partitioning data across executors and building trees on partitions in
  parallel; the natural choice if data already lives in a Spark/Hadoop
  ecosystem.
- **Dask-ML** — closer to a drop-in replacement for the scikit-learn code
  in this repo (`dask_ml.ensemble` mirrors the sklearn API), parallelizing
  and out-of-core-ing the same fit/predict calls across a Dask cluster.

**Feature extraction at scale.** HOG extraction is embarrassingly
parallel — run it as a Spark/Dask map step (or on GPU workers) over the
image stream before training, writing feature vectors to columnar storage
(Parquet) rather than re-deriving them on every training run.

**Incremental growth.** This repo already demonstrates the mechanism
(`/api/train/incremental`, `warm_start=True`): new trees are added to an
existing forest rather than retraining from scratch. At scale, this
becomes a scheduled job that adds trees from each new data batch,
avoiding full-cost retraining as the dataset grows.

**Serving.** Swap Flask's dev server for Gunicorn/uWSGI behind a load
balancer, run multiple stateless API replicas (each loading the same
`rf_model.joblib` from shared storage), and move SQLite to Postgres/MySQL
— `database.py` is written so only that one module needs to change.
Container the app (Docker) and scale replicas horizontally with
Kubernetes/ECS based on request volume; batch scoring jobs for large
backlogs go through `/api/predict/batch`'s pattern, run as a Spark/Dask
job instead of individual HTTP calls.

**Monitoring.** At big-data scale, track prediction-confidence drift and
class-distribution shift over time (the `predictions` table already has
the raw material for this) to know when the forest needs retraining on
fresher data.
