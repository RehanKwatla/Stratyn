"""Standalone V2 inference wrapper for SP-05 (Conservative Risk ML V2)."""
from pathlib import Path
import pandas as pd
from trained_agents_v2.common.specialist_model import SpecialistV2Model

MODEL_DIR = Path(__file__).resolve().parent

def load_specialist() -> SpecialistV2Model:
    return SpecialistV2Model.load(MODEL_DIR)

def predict_ohlcv(symbol: str, stock_df: pd.DataFrame, bench_df: pd.DataFrame) -> dict:
    model = load_specialist()
    return model.predict_from_ohlcv(symbol, stock_df, bench_df).to_dict()
