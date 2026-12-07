"""Ligne de commande : python -m src.pipeline {demo|fetch|train}"""
import argparse
import json
from datetime import date, timedelta

from . import synthetic, train


def main():
    ap = argparse.ArgumentParser(description="Pipeline de prédiction météo pour le Bénin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="données fictives + entraînement (aucune connexion requise)")
    f = sub.add_parser("fetch", help="télécharge les vraies données (Open-Meteo)")
    f.add_argument("--start", default="2021-01-01")
    f.add_argument("--end", default=(date.today() - timedelta(days=6)).isoformat())
    sub.add_parser("train", help="entraîne et évalue à partir de data/processed/dataset.csv")
    a = ap.parse_args()
    if a.cmd == "demo":
        synthetic.save(synthetic.make())
    elif a.cmd == "fetch":
        from .ingestion import build_dataset
        build_dataset(a.start, a.end)
        return
    print(json.dumps(train.run(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
