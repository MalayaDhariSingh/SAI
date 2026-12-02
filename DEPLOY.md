# Deployment

The demo needs the generated scalar, field, conformal-calibration, and benchmark
files under `results/`. Build these before deploying; the app reports a visible
error rather than silently substituting missing models.

## Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. From the repository root, run `make setup && make all && make test`.
   `make all` generates the quick-mode data, models, conformal calibration,
   optimization report, benchmark, and figures.
3. Ensure these generated runtime assets are included in the repository:
   `results/scalar_ensemble.pt`, `results/fno.pt`,
   `results/conformal_calibration.json`, and `results/benchmark.json`.
4. In Streamlit Community Cloud, create an app from that repository and set
   **Main file path** to `app/demo.py`. Select Python 3.11.
5. Deploy. The app uses `requirements.txt`; the `Dockerfile` is for Docker-based
   deployments and local container verification.

## Docker

From the project root:

```sh
make setup
make all
make test
docker build -t sai-surrogate .
docker run --rm -p 8501:8501 sai-surrogate
```

Open <http://localhost:8501>. The Docker image copies the generated `results/`
assets, so run the pipeline before building it.
