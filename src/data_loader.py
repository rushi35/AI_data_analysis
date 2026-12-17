import pandas as pd

def load_data(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        # Try common encodings and delimiter inference.
        try:
            return pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="latin-1")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Unsupported file type. Upload CSV or Excel.")
