# split_repos.py
def train_test_split_repo(df, repo, split_ratio=0.8, mode="cumulative"):
    col = "stars_scaled" if mode == "cumulative" else "delta_scaled"

    data = df[df["repository_id"] == repo].sort_values("timestamp")
    values = data[col].values

    split = int(len(values) * split_ratio)

    train = values[:split]
    test = values[split:]

    return train, test
