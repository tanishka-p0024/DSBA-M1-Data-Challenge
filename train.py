import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold


def listening_features(path, offers):
    with path.open() as source:
        history = json.load(source)
    accounts = history["accounts"]
    if isinstance(accounts, dict):
        accounts = accounts.values()

    artist_genres = {
        row.artist_id: set(row.genres.split("|"))
        for row in offers[["artist_id", "genres"]].drop_duplicates().itertuples()
    }
    snapshot = pd.Timestamp(offers["prediction_at"].iloc[0])
    records = []
    for account in accounts:
        status = account["activity_status"]
        tracks = [
            event for session in account["sessions"] for event in session["tracks"]
        ]
        dates = pd.to_datetime([event["played_at"] for event in tracks], utc=True, format="ISO8601")
        if (dates >= snapshot).any():
            raise ValueError("Unexpected listening event after the prediction cutoff")
        ages = np.asarray((snapshot - dates).total_seconds()) / 86400
        artists = np.array([event["artist_id"] for event in tracks], dtype=str)
        genres = np.array([event["genre"] for event in tracks], dtype=str)
        duration = np.array([event["played_ms"] for event in tracks])
        full = np.array([event["track_ms"] for event in tracks])
        completion = duration / np.maximum(full, 1)
        searched = np.array([event["source"] == "search" for event in tracks], dtype=bool)
        saved = np.array([event["saved"] for event in tracks], dtype=bool)
        track_ids = np.array([event["track_id"] for event in tracks], dtype=str)
        for artist, connections in artist_genres.items():
            row = {
                "music_app_user_id": account["music_app_user_id"],
                "artist_id": artist,
                "activity_status": status,
            }
            if status in ("active", "empty"):
                row["all_sessions"] = len(account["sessions"])
                row["all_plays"] = len(tracks)
                row["all_duration"] = duration.sum()
                row["all_searches"] = searched.sum()
                row["all_saves"] = saved.sum()
                row["all_artists"] = len(set(artists))
                row["all_genres"] = len(set(genres))
                related = np.isin(genres, list(connections))
                target = artists == artist
                row["genre_other_plays"] = (related & ~target).sum()
                row["genre_other_share"] = duration[related & ~target].sum() / max(duration.sum(), 1)
                for name, mask in (("artist", target), ("genre", related)):
                    count = mask.sum()
                    row[f"{name}_plays"] = count
                    row[f"{name}_duration"] = duration[mask].sum()
                    row[f"{name}_duration_share"] = duration[mask].sum() / max(duration.sum(), 1)
                    row[f"{name}_play_share"] = count / max(len(tracks), 1)
                    row[f"{name}_searches"] = (searched & mask).sum()
                    row[f"{name}_saves"] = (saved & mask).sum()
                    row[f"{name}_search_share"] = (searched & mask).sum() / max(count, 1)
                    row[f"{name}_save_share"] = (saved & mask).sum() / max(count, 1)
                    row[f"{name}_completion"] = completion[mask].mean() if count else np.nan
                    row[f"{name}_recent"] = ages[mask].min() if count else np.nan
                    row[f"{name}_unique_tracks"] = len(set(track_ids[mask]))
                    row[f"{name}_listening_days"] = len(set(dates[mask].normalize()))
                    for days in (7, 14, 30):
                        recent = ages < days
                        row[f"{name}_plays_{days}d"] = (mask & recent).sum()
                        row[f"{name}_share_{days}d"] = (mask & recent).sum() / max(recent.sum(), 1)
                row["artist_autoplays"] = (target & ~searched).sum()
                row["artist_searches_listening_share"] = (target & searched).sum() / max(searched.sum(), 1)
            records.append(row)
    return pd.DataFrame.from_records(records)


def tabular_features(data):
    fields = [
        "age", "education", "spending_capacity_band", "home_city", "stated_favourite_genre",
        "past_purchase_count", "first_timer", "typical_ticket_spend", "usual_booking_lead_days",
        "concert_id", "ticket_price", "booking_fee", "discount_pct", "event_page_visits_7d",
        "wishlisted", "travel_search_city",
    ]
    features = data[fields].copy()
    features["total_price"] = data.ticket_price * (1 - data.discount_pct / 100) + data.booking_fee
    features["price_minus_typical"] = features.total_price - data.typical_ticket_spend
    features["price_over_typical"] = features.total_price / data.typical_ticket_spend.replace(0, np.nan)
    lat1, lon1, lat2, lon2 = (
        np.radians(data[field]) for field in ("home_lat", "home_lon", "venue_lat", "venue_lon")
    )
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    features["distance_km"] = 12742 * np.arcsin(np.sqrt(a.clip(0, 1)))
    features["home_matches_venue"] = (data.home_city == data.venue_city).astype(int)
    features["travel_matches_venue"] = (data.travel_search_city == data.venue_city).astype(int)
    concert = pd.to_datetime(data.concert_at, utc=True, format="mixed").dt.normalize()
    arrival = pd.to_datetime(data.travel_search_arrival, utc=True, format="mixed").dt.normalize()
    features["arrival_days_before_concert"] = (concert - arrival).dt.days
    features["booking_days_until_concert"] = (
        concert - pd.to_datetime(data.prediction_at, utc=True, format="mixed")
    ).dt.days
    features["lead_days_minus_usual"] = features.booking_days_until_concert - data.usual_booking_lead_days
    features["favourite_matches"] = [
        int(fav in genres.split("|"))
        for fav, genres in zip(data.stated_favourite_genre, data.genres)
    ]
    features["linked_account"] = data.music_app_user_id.notna().astype(int)
    for name in ("event_page_visits_7d", "wishlisted", "total_price", "distance_km"):
        by_user = features[name].groupby(data.user_id)
        features[f"{name}_other_mean"] = (by_user.transform("sum") - features[name]) / (
            by_user.transform("count") - features[name].notna()
        ).replace(0, np.nan)
        features[f"{name}_rank"] = by_user.rank(method="average", ascending=False)
    return features


def feature_sets(data, directory):
    base = tabular_features(data)
    music = listening_features(directory / "music_app.json", data)
    music = data[["music_app_user_id", "artist_id"]].merge(
        music, on=["music_app_user_id", "artist_id"], how="left", validate="many_to_one"
    ).drop(columns=["music_app_user_id", "artist_id"])
    music["activity_status"] = music.activity_status.fillna(
        pd.Series(np.where(data.music_app_user_id.isna(), "unlinked", "missing"))
    )
    for col in ("artist_plays", "artist_duration", "artist_searches", "artist_saves",
                "genre_play_share", "artist_plays_14d"):
        grouped = music[col].groupby(data.user_id)
        music[f"{col}_rank"] = grouped.rank(method="average", ascending=False)
        music[f"{col}_above_user_mean"] = music[col] - grouped.transform("mean")
    return base, pd.concat([base, music], axis=1)


def best_threshold(y, probabilities):
    order = np.argsort(-probabilities, kind="stable")
    scores = probabilities[order]
    size = np.arange(1, len(y) + 1)
    f1_values = 2 * np.cumsum(y[order]) / (size + y.sum())
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    return float(scores[ends[np.argmax(f1_values[ends])]])


def metrics(y, proba, fold_index):
    hard = np.zeros(len(y), dtype=bool)
    for fold in np.unique(fold_index):
        valid = fold_index == fold
        threshold = best_threshold(y[~valid], proba[~valid])
        hard[valid] = proba[valid] >= threshold
    threshold = best_threshold(y, proba)
    return {
        "f1_oof_fold_threshold": float(f1_score(y, hard)),
        "f1_each_fold": [float(f1_score(y[fold_index == f], hard[fold_index == f]))
                         for f in np.unique(fold_index)],
        "f1_at_0_5": float(f1_score(y, proba >= 0.5)),
        "precision": float(precision_score(y, hard)),
        "recall": float(recall_score(y, hard)),
        "average_precision": float(average_precision_score(y, proba)),
        "submission_threshold": threshold,
    }


def fit_cv(name, features, y, splits, threads):
    features = features.copy()
    categories = list(features.select_dtypes(include=["object", "string"]).columns)
    is_catboost = name.startswith("cat")
    for col in categories:
        values = features[col].fillna("__MISSING__").astype(str)
        features[col] = values if is_catboost else values.astype("category")
    oof = np.zeros(len(y))
    test = np.zeros(len(features) - len(y))
    for fold, (fit, valid) in enumerate(splits):
        if is_catboost:
            depth = 5 if name.endswith("5") else 7
            iterations = 650 if depth == 5 else 850
            model = CatBoostClassifier(
                iterations=iterations, depth=depth, learning_rate=0.055, l2_leaf_reg=6,
                random_seed=42 + fold, thread_count=threads, verbose=False,
                allow_writing_files=False, cat_features=categories,
            )
        else:
            model = LGBMClassifier(
                n_estimators=450, learning_rate=0.035, num_leaves=23, min_child_samples=85,
                reg_lambda=4, colsample_bytree=0.8, verbosity=-1, n_jobs=threads,
                random_state=42 + fold,
            )
        model.fit(features.iloc[fit], y[fit])
        oof[valid] = model.predict_proba(features.iloc[valid])[:, 1]
        test += model.predict_proba(features.iloc[len(y):])[:, 1] / len(splits)
    return oof, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Directory containing extracted Kaggle files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.data / "train.csv")
    test = pd.read_csv(args.data / "test.csv")
    sample = pd.read_csv(args.data / "sample_submission.csv")
    assert set(train.user_id).isdisjoint(test.user_id)
    assert test.row_id.is_unique and sample.row_id.is_unique
    assert len(test) == len(sample) == 20000 and set(test.row_id) == set(sample.row_id)
    y = train.pop("buy").to_numpy()
    data = pd.concat([train, test], ignore_index=True)
    base, full = feature_sets(data, args.data)
    print(f"Prepared {base.shape[1]} CSV and {full.shape[1]} combined features.", flush=True)
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        train, y, train.user_id
    ))
    fold_index = np.empty(len(y), dtype=int)
    for fold, (fit, valid) in enumerate(splits):
        assert set(train.user_id.iloc[fit]).isdisjoint(train.user_id.iloc[valid])
        fold_index[valid] = fold
    results = {}
    predictions = {}
    for name, features in (("cat_csv_5", base), ("cat_music_5", full),
                           ("lightgbm_music", full), ("cat_music_7", full)):
        predictions[name] = fit_cv(name, features, y, splits, args.threads)
        results[name] = metrics(y, predictions[name][0], fold_index)
        print(name, results[name], flush=True)

    ensemble = ("cat_music_5", "lightgbm_music", "cat_music_7")
    predictions["ensemble"] = tuple(np.mean([predictions[name][i] for name in ensemble], axis=0)
                                    for i in range(2))
    results["ensemble"] = metrics(y, predictions["ensemble"][0], fold_index)
    winner = max(results, key=lambda name: results[name]["f1_oof_fold_threshold"])
    threshold = results[winner]["submission_threshold"]
    hard = (predictions[winner][1] >= threshold).astype(int)
    submission = sample[["row_id"]].merge(
        pd.DataFrame({"row_id": test.row_id, "buy": hard}),
        on="row_id", validate="one_to_one", how="left",
    )
    assert submission.buy.isin([0, 1]).all() and len(submission) == 20000
    submission.to_csv(args.output / "submission.csv", index=False)
    report = {
        "selected_model": winner,
        "test_positive_count": int(hard.sum()),
        "train_positive_rate": float(y.mean()),
        "results": results,
    }
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
