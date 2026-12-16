# EEG_neuroheadset_project

## 67!!!!


DATA FROM: https://www.openml.org/search?type=data&id=1471

## Run the REST API & GUI

Start the FastAPI server:

```bash
.venv/bin/uvicorn api.app:app --reload
```

- Web GUI: http://127.0.0.1:8000/
- Swagger API Docs: http://127.0.0.1:8000/docs

To retrain and regenerate the saved models, ICA preprocessor, and held-out test CSV:

```bash
.venv/bin/python -m src.train
```

