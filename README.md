# Car Price Prediction — Deployment

This deployment app matches the uploaded notebook's trained pipeline and feature names.

## 1. Export the model from Google Colab

Run all notebook cells through the cell that trains `model` (the notebook's model variable is a scikit-learn Pipeline). Then run:

```python
import joblib
import sklearn

joblib.dump(model, "car_price_model.pkl")
print("Saved car_price_model.pkl")
print("scikit-learn version:", sklearn.__version__)

from google.colab import files
files.download("car_price_model.pkl")
```

Keep the printed scikit-learn version. Use that same version in `requirements.txt` if possible, for example `scikit-learn==<printed-version>`, to avoid pickle compatibility issues.

## 2. Project files

Upload these files to the root of one GitHub repository:
- `app.py`
- `requirements.txt`
- `car_price_model.pkl` (downloaded from Colab)

## 3. Run locally (optional)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 4. Deploy on Streamlit Community Cloud

1. Push the three files to GitHub.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app** / **Deploy an app**.
4. Select the repository, branch (usually `main`), and main file path `app.py`.
5. Click **Deploy** and wait for the build to finish.

The app reads the categorical dropdown options from the same CarDekho CSV URL used by the notebook. It does not retrain the model in the web app.
