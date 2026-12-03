from http.server import BaseHTTPRequestHandler
import json, os, pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder


# --- Custom classes/functions used inside your pickled preprocessor ---
class ModifiedLabelEncoder(LabelEncoder):
    def fit_transform(self, y, *args, **kwargs):
        return super().fit_transform(y).reshape(-1, 1)

    def transform(self, y, *args, **kwargs):
        return super().transform(y).reshape(-1, 1)


def divide_by_12(x):
    return x / 12


def same(x):
    return x


_LOCAL = {
    "ModifiedLabelEncoder": ModifiedLabelEncoder,
    "divide_by_12": divide_by_12,
    "same": same,
}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name in _LOCAL:  # pickled as __main__.<name> in Colab
            return _LOCAL[name]
        return super().find_class(module, name)


_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "loan_model.pkl")
with open(_MODEL_PATH, "rb") as f:
    _bundle = _Unpickler(f).load()
PREPROCESSOR = _bundle["preprocessor"]
MODEL = _bundle["model"]
_TARGET_ENC = PREPROCESSOR.named_transformers_["Label Label encoder"]

NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
           "Loan_Amount_Term", "Credit_History"]
CATEGORICAL = ["Gender", "Married", "Dependents", "Education",
               "Self_Employed", "Property_Area"]


def predict(data: dict) -> dict:
    row = {c: float(data[c]) for c in NUMERIC}
    row.update({c: str(data[c]) for c in CATEGORICAL})
    # The preprocessor also encodes the target column, so give it a valid dummy value.
    row["Loan_Status (Approved)"] = _TARGET_ENC.classes_[0]
    df = pd.DataFrame([row])
    X = PREPROCESSOR.transform(df)[:, :-1]
    pred = int(MODEL.predict(X)[0])
    label = str(_TARGET_ENC.classes_[pred])
    return {"label": label, "approved": label.strip().lower() in ("y", "yes", "1", "true")}


class handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, predict(data))
        except Exception as e:
            self._send(400, {"error": str(e)})
