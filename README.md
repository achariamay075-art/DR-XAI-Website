# DR-XAI Website — Deployment Starter

This package turns the DR-XAI mini-project into a public Streamlit website.
It includes a browser UI, five-class prediction display, confidence scores,
a LIME explanation button, reset, project/team details, and a medical disclaimer.

## Important before deployment

This starter expects your trained model to be named:

`best_dr_model.keras`

Place that file in the same folder as `app.py`.

The code assumes:
- 5 output classes in this order:
  1. No DR
  2. Mild DR
  3. Moderate DR
  4. Severe DR
  5. Proliferative DR
- RGB input images
- images resized to the dimensions saved in the model (the project notes say 128x128)
- pixel values scaled by dividing by 255

**You must confirm that image preprocessing and class order match your exact `train.py`.**
If training used another preprocessing function or class-index order, update `preprocess_pil()`,
`lime_predict()`, and `CLASS_NAMES` in `app.py` before deployment. A mismatch can produce
incorrect predictions.

## Folder structure

```text
DR-XAI-Website/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── best_dr_model.keras        # copy your trained model here
└── .streamlit/
    └── config.toml
```

## A. Test on your laptop

1. Open PowerShell.
2. Go to your project folder:
   ```powershell
   cd C:\Users\achar\OneDrive\Desktop\DR-XAI
   ```
3. Copy `app.py`, `requirements.txt`, `.gitignore`, and `.streamlit` from this starter
   into your project folder, or use this folder as a new deployment project.
4. Copy your trained `best_dr_model.keras` into the same folder as `app.py`.
5. Activate your environment:
   ```powershell
   .\venv311\Scripts\activate
   ```
6. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
7. Start the website locally:
   ```powershell
   python -m streamlit run app.py
   ```

If TensorFlow is still blocked by Windows Application Control, local testing will fail
at model import. Do not disable or bypass the policy. You can continue with cloud deployment;
the cloud runtime is separate from your laptop.

## B. Put the website on GitHub

1. Create or sign in to a GitHub account: https://github.com/
2. Create a new repository named `DR-XAI-Website`.
3. Choose **Public** if you are comfortable making the source code and model file public.
   If the model or dataset must remain private, use a private repository and authorize
   Streamlit Community Cloud to access it.
4. Upload `app.py`, `requirements.txt`, `.gitignore`, `.streamlit/config.toml`,
   `README.md`, and `best_dr_model.keras`.
5. Do not upload your complete training dataset, virtual environment, Kaggle credentials,
   passwords, or private tokens.

### Model-file size

GitHub blocks ordinary files larger than 100 MB. If your `.keras` file is over 100 MB,
do not try to force it into a normal Git commit. Use a supported model-storage option
and adapt the app to download the model securely at startup, or ask for help choosing
a host/storage arrangement.

## C. Deploy with Streamlit Community Cloud

1. Open https://share.streamlit.io/
2. Sign in with GitHub.
3. Authorize Streamlit to access the repository.
4. Click **Create app**.
5. Select your repository `DR-XAI-Website`.
6. Select branch `main`.
7. Set the main file path to `app.py`.
8. In **Advanced settings**, select Python 3.11 if offered.
9. Click **Deploy**.
10. Wait for the app to install dependencies and start. Streamlit will provide a URL
    ending in `streamlit.app`.

The first deployment may take several minutes. If it fails, open the app's deployment
logs and share the complete error text.

## D. Verify the live website

- Open the URL in a private/incognito browser window.
- Upload a JPG or PNG retinal image.
- Click **Analyze image**.
- Confirm the displayed class and confidence.
- Click **Generate LIME explanation**.
- Try **Reset** and upload another image.

## Known limitations and safety

- The web app uses the trained model file you provide; this package does not train a new model.
- The code is a deployment starter and must be checked against the exact training preprocessing
  and class mapping before being used for project demonstration.
- The project's previously reported test accuracy was 48.75%, with uneven class-wise performance.
- This is an academic prototype, not a clinically validated medical device. Do not use it for
  diagnosis, screening, triage, treatment, or medical decisions.
- Uploaded retinal images are processed by the deployed app. Do not upload identifiable
  patient information without appropriate consent and privacy safeguards.
